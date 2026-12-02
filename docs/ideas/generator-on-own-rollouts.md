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


### 2026-12-02: SpecGen v3-maxrl (Centered MaxRL + Frozen `SpecUni`-Verifier Dual-Clip RIPO + Jeffreys KL, Zero DPO)

Warm-started from `SpecGen v2` `best.pt` on 2,000 unique strictly V4-clean real MS/MS owners (`50% >=450 Da`, `G=16`
`FormulaConstrainedGrammar` v2 rollouts, zero-disk in-memory `SpecUni data10x` `ll_fwd + r_cross` verifier, `184.85s` /
`6.92G` VRAM). Beat `v2_best` on standalone `NP500` `Hits@512` (`195 -> 198/500` at `T=1.0`, `187 -> 192` at `T=0.85`),
`valid@512` across all 4 panel/T cells (`+1.0%` to `+2.3%`, `uniq@512 >= 220` at `T=1.0`), single-temperature reranking
(`NP500 T=1.0` `SpecUni v3` `.18325 -> .18673`, `blend .18418 -> .18901`; `z_np T=0.85` `SpecUni v3` `.03346 -> .04170`),
and added `+14` brand-new `NP500` hits over `v2_best` (`185 -> 199/500`; `+11` over `v2_all`, `199 -> 210/500`) and `+2`
new `z_np` hits (`21 -> 23/204`). Union `T=0.85 U T=1.0` trailed `v2_best_union` (`NP500` `SpecUni v3 .18679` vs `.18880`,
`z_np` `reach@48 18` vs `21`, `Fwd5 .04686` vs `.05155`) ([v3-maxrl record](../experiments/2026-12-02_specgen_v3-maxrl.md)).

Failure locus: objective (RL sharpened logits enough to raise `z_np` NLL `31.07 -> 37.30` and
collapse `T=0.85/T=1.0` union diversity gain from `+6/+2` to `+1/0`; decoding at `T=1.0 U T=1.15` or adding a small
supervised CE replay term alongside Jeffreys KL remains untested).

### 2026-12-02: SpecGen v3 (`T=1.0 U T=1.15`) & SpecGen v3.1 (`alpha_ce=0.12` GT CE Replay, Zero DPO)

1. Decoding `v3_best` at `T=1.0 U T=1.15` restored `NP500` union diversity (`reach@48` `179 -> 185`) and beat
`v2_best_union` across every `NP500` rerank metric (`SpecUni v3` `.18880 -> .19249` [`t1=73`], `SpecUni data10x`
`.19034 -> .19264`, `Blend` `.19158 -> .19609`), adding `+17` brand-new `NP500` hits (`185 -> 202/500`) and `+2`
`z_np` hits (`21 -> 23/204`), though standalone `z_np` `reach@48` stayed `18` vs `21`.
2. Adding `alpha_ce=0.12` hard GT CE replay (`SpecGen v3.1`) lifted `valid@512` to all-time highs (`z_np 76.41%`,
`NP500 76.96%`), set new `NP500 T=1.0` single-T records (`writer_cond .15826`, `Fwd5 .16969` [`t1=60`], `SpecUni v3`
`.19120` [`t1=72`]), and hit `z_np` `Fwd5 .05396` (`t1=9`) / `Blend .04353`, but in-distribution GT CE was tiny
(`0.044–0.064`), so `alpha_ce=0.12` left `z_np` NLL at `36.05` (`>32.0`) and `z_np` `reach@48` at `17–18`
([v31-cereplay record](../experiments/2026-12-02_specgen_v31-cereplay.md)). Follow-up `v3.1b` (`alpha_ce=1.0,
beta_kl=0.50`) pinned `z_np` NLL at `31.80` (`valid=0.904`, `kl=0.0059`), pending held-out decode.

Failure locus: objective weighting (`alpha_ce=0.12` on already-low-CE training owners contributed `~0.006` loss,
under-anchoring held-out NLL; `alpha_ce=1.0, beta_kl=0.50` fixed NLL drift at `31.80`, decode pending).
