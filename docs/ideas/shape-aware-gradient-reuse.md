---
idea: shape-aware-gradient-reuse
title: Spend spare activation memory on live gradients
status: building
since: 2026-12-11
topics: speed, forward-model, training-recipe
pitch: Keep each live backward's useful activations according to its packed shape and recompute only what exceeds its memory budget.
---

# Spend spare activation memory on live gradients

## Claim

A few large molecules force expensive recomputation on the entire training population when checkpointing is a model-wide switch. The input pack already knows the shapes of the expensive intermediate arrays. Allocate saved activations to the blocks with the greatest replay work per byte. Keep them only for the current autograd graph, recompute the rest, and spend the recovered capacity on more exact end-to-end comparisons. Every arm keeps its own gradients, raw ranking inputs and update sequence.

## Attempts

### 2026-12-11: V33 cascade and energy replay

[Measure](../experiments/2026-12-11_v33_gradient-cost.md) the distribution of per-question work, remove rematerialization where the saved tensors fit, and test the derivative against the checkpointed baseline.

Failure locus: budget

Cost of differentiating the current live Forward. No change to candidate generation, truth policy or statistical objective.

### 2026-12-11: Initial measurement

[CPU checks](../experiments/2026-12-11_v33_gradient-cost.md) reduced 18 invocations to 12 on a four-scan example with all 399 active parameter gradients unchanged. Over 512 measured training shapes, the estimated one-GiB policy would avoid 52.4% of checkpointed block calls in a random K32 proxy and 46.9% when selecting the largest molecules.

Failure locus: budget

Limited leverage on the whole update. The initial all-candidate discovery pass and unsaved modules leave the predicted total work reduction much smaller than the replay savings. No CUDA throughput measurement yet.
