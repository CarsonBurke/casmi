---
date: 2026-10-01
line: legacy
arm: forward-model-modded-nanogpt-recipe
status: completed
result: modded-nanogpt recipe (Muon, EMA, QK-norm, ReLU2) beats base by ~0.1 nats val ll/peak at 5k (-2.06 -> -1.96; EMA -2.09 -> -1.93); adopted as default
topics: forward-model, training-recipe
moved_from: ABLATIONS.md line 2356 at b2b89c7b
---
### Forward model: modded-nanogpt recipe (adopted)

Muon (lr 0.02, momentum 0.95, Nesterov) on hidden matrices, AdamW elsewhere; EMA 0.999 evaluated
next to the raw weights; QK RMS-norm; zero-init output projections; ReLU². All four changes are
bundled.

Held-out spectrum log-likelihood per peak (higher is better), at matched steps of the same 57.6k-step
schedule:

| step | base | base EMA | recipe | recipe EMA |
|---|---|---|---|---|
| 1k | −2.60 | −2.61 | −2.28 | −2.25 |
| 3k | −2.19 | −2.18 | −2.07 | −2.10 |
| 5k | −2.06 | −2.09 | −1.96 | −1.93 |

The gap (about 0.1 nats at 5k) was stable and far beyond eval noise. The base run was stopped and
the recipe became the default. The recipe run continues: −1.80 / −1.78 (EMA) at 18k.

