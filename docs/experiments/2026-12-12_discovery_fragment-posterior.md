---
date: 2026-12-12
line: discovery
arm: fragment-posterior
status: planned
result: unknown
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/poly_folds.py
---

## 2026-12-12: fragment-posterior (discovery)

[42035](2026-12-12_discovery_fragment-polynomial.md) historical +.00447 W1 −.00118. [42041](2026-12-12_discovery_fragment-transfer.md) loss 5.75979. Records search Fisher and conditional fragmentation found [38684](2026-12-12_discovery_transfer-residual.md) surface context residuals, [reaction memory](../ideas/reaction-memory.md), no bond posterior inversion of the percolation process. Test [fragmentation posterior](../ideas/fragmentation-posterior.md).

Backpropagate measured log likelihoods through the probability of charge origin, edge transmission, H exchange, adduct shifts and the mixture. Gradients with respect to local logits give posterior minus prior statistics. Predict that a learner reading their alignment with local chemistry can beat direct likelihoods on isomers. Train on the 15 highest price FIT slots, forcing the answer for supervision when missing. Validate forced and natural membership separately. No new access to protected roles. Preserve the same physical candidates across controls.

Out-of-family feature generation for training. Split 61952 by next hash bit after the four-bit validation designation. Two models each see half and predict the complementary half. Hold 4008 out of all gradient updates. Fixed pass 32, no checkpoint choice from validation in feature extraction. Evaluate held and exposed panels with 42041 for full sample size. Also measure transfer at matched fold sizes before relying on that extrapolation. Predict each half achieves mean NLL <5.87. Same trainer, forward, kernels, acquisition draw and batching as 42041, 5G host 6 GiB device 2 CPUs 99s per fit, .012 CPU-h ~35 GPU-s 3.1 GiB RSS, minimum ~24s updates by 42041 and ~6s validation and staging. Two independent queue jobs.

### 2026-12-12 · Forward models

42045/46 trained 30813 and 31139 owners, held 4008 NLL 5.80088 and 5.79524. Parallel elapsed 58.22 and 58.39s (~29s each normalized to exclusive device throughput), 63.02/63.16 process CPU-s incl concurrent waits on device, RSS 3.04 GiB each, 2.14/2.16 GiB anonymous and 2.77 device each.
Features average four paired observations by crossing each of four trees with the corresponding midpoint quartile of acquisition index. This is approximate quadrature, not a Cartesian product. Use upward- and downward-oriented H logit gradients at opposite endpoints, summed across incident edges, and global shift and mixture evidence. Charge prior and gradient are native. Average with uniform weights including repeat acquisitions when few exist. A score function relates to posterior occupancy under each normalized detector separately and includes the derivative of the normalization term. No joint nominal/fine likelihood claim. Apply to the complete FIT slate, full model validation and one matched-size model on validation (select the opposite hash bit just as in training).
Test endpoint derivatives against a manual VJP on small controlled tree inversions, detector normalization and correct padding. GPU 4G host 5 GiB device 2 CPUs 54s .004 CPU-h 13 GPU-s 2 GiB RSS vs 42039 fixture and network construction. Cost profile on up to 8192 actual FIT positives from the validation and training schedules, 5G host 7 GiB device 2 CPUs 73s .009 CPU-h 18 GPU-s 3.2 GiB RSS vs 42040 setup and 32768 transforms.
