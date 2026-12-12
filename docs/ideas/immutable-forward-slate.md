---
idea: immutable-forward-slate
title: Reuse an unchanged full-slate physical calculation at every frozen update
status: open
since: 2026-12-11
pitch: Compute a spectrum model once per unchanged acquisition and ordered candidate slate, preserving full numerical precision before every trainable layer.
topics: forward-model, training-recipe
---

# Reuse an unchanged full-slate physical calculation at every frozen update

## Claim

Conditional on a fixed physical model and a complete, identical set of candidates, all gradient-free evidence and the shared axis over predicted absent ions can be replayed. Keep the fragment posterior moments before their first learned projection. A single pass can support every subsequent iteration of the learned comparative ranker, including the learned fragment bridge. Bind storage lifetime to the creating process, model state, ordered proposals, acquisition, packing algorithm and settings. Recompute on any genuine change.

## Attempts

### 2026-12-11: Lossless frozen observations

[Physical readback](../experiments/2026-12-11_v33_frozen-reuse.md) on real training inputs gave exact CPU gradients. One complete CUDA question matched stored evidence bitwise. Repeated fresh calls also moved BF16 outputs, which requires separating storage equality and training reproducibility. Larger admission profile 36239 precedes any frozen fit.

Failure locus: pending

### 2026-12-11: Host overlap

[Bounded prefetch](../experiments/2026-12-11_v33_frozen-prefetch.md) on three real slates preserved every stored tensor. Warm CPU packing through decode fell from 9.90 to 6.82 ms per bag. Repeated molecule work disappears on hits. Page residency and full GPU step cost remain open.

Failure locus: pending

### 2026-12-11: Training shapes on CUDA

[36239](../experiments/2026-12-11_v33_frozen-reuse.md) confirmed exact physical fields for 12 slates and 2.58× synchronized hit speed. This does not measure any gain for an updating physical model. End-to-end matched accuracy remains undetermined after the live training checks failed.

Failure locus: comparison
