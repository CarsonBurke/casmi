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
