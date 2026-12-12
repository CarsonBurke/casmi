---
idea: inverse-direction-coverage
title: Preserve independent directions in the learned molecular comparison
status: open
since: 2026-12-12
pitch: Train the normalized spectral and molecular representations to carry independent directions of evidence instead of repeatedly representing common distinctions.
---

# Preserve independent directions in the learned molecular comparison

## Claim

The nominal width of an embedding is useful only to the extent that different directions control different comparisons. Make spectral and molecular encoders preserve distinct, repeatable evidence across structures and acquisitions. The learned score should keep common chemistry while representing the atypical distinctions that determine the first result among close alternatives. Give the model an optimization target for its use of coordinates alongside the identification objective. A direct measure on normalized vectors is the frame potential, the sum of squared pairwise cosines. Penalize excess concentration over unrelated measured examples while retaining useful similarity within chemical families. A conditional version can apply the same principle within a formula to favor directions that distinguish otherwise interchangeable structures. Preserve the same molecular and query encodings for inference and use the regularizer only during training.

## Attempts

### 2026-12-12: Motivation from single-model width

[38359](../experiments/2026-12-12_discovery_capacity.md) measured effective rank 50.93 → 52.24 for the linearized learned score after the learned comparison grew from 256 to 1,024 dimensions. Just 0.60% of squared singular-value mass of the larger product lay beyond mode 256. This does not identify the rank of the nonlinear score on the population. A training test should measure both the actual normalized-vector geometry and independent ranking accuracy. Record searches found no direct test of the frame potential in this inverse. [An earlier CSLS intervention](../experiments/2026-11-25_gemini_pretrain-qbag-v1.md) changed training scores and had a null direction absent at inference.

Failure locus: review

### 2026-12-12: Actual nonlinear geometry on the complete FIT population

[Frame moments](../experiments/2026-12-12_discovery_retrieval-frame.md) measures both learned normalized towers and how their directions align through the actual comparison.

Failure locus: pending

### 2026-12-12: 41121 rank and agreement, 41176–78 production

[Spread](../experiments/2026-12-12_discovery_retrieval-frame.md) raised effective rank from 131/110 to 454/426 while losing .01390 native RR. Agree gained .02019 on 1,721 sparse supplied TRAIN owners. [Production](../experiments/2026-12-12_discovery_retrieval-agree.md) sparse .25 within-formula v13 ranking lost .01021/.00554/.00383 on W1/H1/NP500. Axis and literal audits passed.

Failure locus: objective and comparison. More directions need not be informative. Supplied-formula native and exposed cross-source product reranking are different decisions.
