---
date: 2026-12-11
line: discovery
arm: local-model
status: running
result: unknown
topics: inverse, architecture, neural-ranker, eval-protocol
code: src/casmi/inverse/local_model.py, tests/test_inverse_local_model.py
---

## 2026-12-11 · What if different feature families can condition each other before their first sum?

[38073](2026-12-11_discovery_refit-model-history.md) gave .50233 joint against .42077 Stage A with radius-two bits. [38057](2026-12-11_discovery_isomer-fit.md) with catalogue competitors reached .52845 on the same 18,038 TRAIN receivers with supplied formula. [38151](2026-12-11_discovery_isomer-weights.md) found the first affine structure path supplied .7869 of shared preference projection on 441 close pairs. [38161](2026-12-11_discovery_stem-scale.md) found that equalizing scales reduced both-correct from 115 to 106. Manipulating scales alone is a weak hypothesis. [38138](2026-12-11_discovery_scan-fit.md) projected observed products across measurements without changing the structure path and gave .52568. Records searches for bilinear and cross-channel found score fusion and transfer work but no paired test of pre-sum interactions in the catalogue towers.

**Mechanism.** Four spectral projections represent fine fragments, fine losses, nominal fragments and losses, then the remaining precursor, isotope, polarity and acquisition coordinates. Four structure projections represent Morgan radius two, Morgan radius three, atom pairs and torsions. Partition the original first-layer matrices. Keep their normalized sum and add a learned projection of the within-group products (first × second, third × fourth) and between-group product ((first + second) × (third + fourth)). Each product is elementwise in the learned hidden space, standardized independently. This makes the derivative of a fragment direction depend on the loss direction, and that of a local environment depend on longer-range context. Two inputs with the same additive sum can yield different products. The candidate-independent inner product, fixed bit coordinates and auxiliary prediction continue to use the same dimensions and objective.

**Limit.** This sees the pooled input and the same fingerprint collisions as 38057. It can recover information lost by summing channel projections, but nothing lost earlier in spectrum preparation or fingerprinting. Both towers change together. Their independent value would need separate ablations. Counts from TRAIN pairs with both recorded drawings present are a mechanism check. For grade use catalogue representatives, fixed formula, all 18,038 owner outcomes including 446 misses, paired family uncertainty with adjustment across jointly tested models. No board forecast.

**Prediction.** Keep all 24 epochs, fit roles, schedule, BCE and ranking terms, catalogue sample and BF16 paths of 38057. Predict .5340 RR@25 for local, +.00555 vs catalogue. Predict 127/438 both-correct among close recorded spectra with available catalogue representative, vs 118/438 in [38122](2026-12-11_discovery_isomer-exchange.md), and median query cosine under .925 for the acquisition-matched learned branch if measured. A larger assignment count with unchanged direct choices would implicate remaining preference calibration. A drop in catalogue RR would motivate separating the two towers before attributing a mechanism.

**Compute.** One synthetic CPU suite via cpujob, 1 CPU, 3 GiB, 29 s. Forecast 2–6 CPU-s (.0017 CPU-h), .8 GiB RSS, .48 GiB anonymous vs 1.6 CPU-s and .4 GiB anonymous largely for imports. No data products or GPU jobs here. The joint trainer owns measured GPU profiles, fit and grade. Four slices of a projection require the same input contraction as the original. Each tower adds one 768 × 256 projection (393,216 weights across both towers), three normalized products and reductions. At 1,024 queries and about 9,700 candidates per step this adds about 4.2 GFLOP per forward and 21 TFLOP per 1,680-update fit including backward. Expect activation bandwidth and split GEMMs to dominate the increment, about 1–3 ms per step, with .35–.85 GiB additional peak GPU allocations. Forward performance and memory require the real profile.
