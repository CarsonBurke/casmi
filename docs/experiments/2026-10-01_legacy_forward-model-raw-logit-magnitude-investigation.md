---
date: 2026-10-01
line: legacy
arm: forward-model-raw-logit-magnitude-investigation
status: completed
result: diagnostic only: raw logit absmax peaked 36.8 without val collapse (val_ll best -1.7587, EMA -1.7439); no clamp justified, soft cap 30 tanh(z/30) adopted anyway, effect not isolated
topics: forward-model, training-recipe
moved_from: ABLATIONS.md line 2374 at b2b89c7b
---
### Forward model: raw logit magnitude investigation (2026-10-01)

Read-only analysis of the original dynamic-batch recipe run, `runs/forward/mn/tb`, through
step 41,400, and its saved weights; no new training or model replay. This is a diagnostic,
not an ablation or evidence for leaderboard quality.

* `diag/logit_absmax` first exceeded 30 at step 23,700 (30.59), peaked at step 36,600 (36.81),
  and ended at 33.49. It measures raw pair/item logits before the validity mask and spectrum
  normalization, including chemically invalid channels; it records neither sign nor valid-item spread.
* At the maximum, the gradient norm was 0.615 and the noise-gate mean/min/max were
  −1.06 / −3.27 / 3.46. Validation did not collapse: raw val_ll improved from −1.7800 at
  23k to its best −1.7587 at 32k; EMA reached −1.7439 at 40k. At 41k raw/EMA were
  −1.7620 / −1.7468, with explained intensity about 0.628.
* The 41k checkpoint had finite parameters. The item-head LayerNorm scale RMS was 1.73
  (initialized to 1), and output-weight RMS was 0.251 (expected initial RMS about 0.051).
  Learned affine normalization and the unbounded output projection permit scores above 30.
  Hidden Muon matrices had no weight decay; `frag_proj.weight` RMS was 3.30. These are endpoint
  measurements, not proof of which parameter changes caused the crossing.
* Float32 max-subtracted log-sum-exp has no special numerical boundary at a raw magnitude of 30.
  Only a shared shift over all pairs/items of a spectrum cancels; shifts varying by fragment can
  affect probabilities. Large relative gaps can still suppress item gradients.

Decision: no clamp or training change justified by this scalar. There is no observed recurrence of
the earlier all-noise collapse. To distinguish valid-distribution sharpening, baseline movement,
and invalid-channel extremes, a future replay/run should measure signed valid extrema, per-spectrum
valid-item spread/entropy, and gradient contribution from matched items. Existing logs cannot
establish which explanation dominates.

Update: a soft cap was adopted anyway as a recipe default (30 tanh(z/30), modded-nanogpt's form;
`diag/logit_absmax` still reports raw logits). It first ships in the v2 forward retrain together
with the static-batch changes below, so its effect is not isolated.

