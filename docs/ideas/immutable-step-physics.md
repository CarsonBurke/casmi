---
idea: immutable-step-physics
title: Share invariant Forward and judge work across each optimizer update
status: building
since: 2026-12-11
pitch: Spend device time on physical evidence and parameter changes by sharing invariant measurements and using compact Jacobians for the sampled rows.
topics: speed, forward-model, training-recipe
---

# Share invariant Forward and judge work across each optimizer update

## Claim

Treat one optimizer update as the unit of work for the weights and one measured slate as the unit for peak metadata. A diagnostic of the pre-update weights has one exact value across all accumulated questions. The gradient-bearing physical scan subset needs only its own rows and a gather from the judge's adjoint. The full slate remains available to peak discovery and every comparative layer. Index each observation, per-scan template and physical row once. Execute the training graph without waiting on the host for quantities that no later decision reads.

## Attempts

### 2026-12-11: Share physical metadata and compact the selected gradient

[Live dispatch profile](../experiments/2026-12-11_v33_live-launches.md) preserved 463 fields on one real four-scan example, cut the selected gradient grid in half at K4/Kgrad2, and projected 7.87% fewer eager dispatches at accumulation eight. Concatenating rival comparisons moved tied gradients by up to 9.54e−7. Sharing only membership, labels and counts retained exact CPU gradients on all direct comparisons.

Failure locus: budget

The measured work reduction concentrates on the decoupled diagnostic and dispatch overhead. GPU wall time, occupied compute and savings from other parts of Forward remain open.

### 2026-12-11: CUDA with perturbed heads

[Eight paired examples](../experiments/2026-12-11_v33_live-launches.md) reduced elapsed training compute by 21.2% at fixed K128 and Kgrad32. Same top one and top-25 sets, some interior rank changes also present on repeats. The timed section excludes parameter updates.

Failure locus: budget
