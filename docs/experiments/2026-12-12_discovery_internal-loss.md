---
date: 2026-12-12
line: discovery
arm: internal-loss
status: running
result: unknown
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/internal_loss.py, scripts/discovery/internal_loss_fit.py
scratch: data/tmp/discovery_internal_loss_20261212/
---

## 2026-12-12 · Can internal pairs identify a chemically meaningful step beyond two cuts?

Search for ion transition, internal transitions, neutral loss, trajectory-ladder and path-ladder. [39253](2026-12-12_discovery_trajectory-ladder.md) improved a primary-only reader by .010876 on 18,038 supplied inventories, but [39524/25](2026-12-12_discovery_trajectory-ladder-raw.md) showed an earlier gate admits harder rivals and loses historical raw. [39651/52](2026-12-12_discovery_trajectory-null.md) found large selection effects across formulas. [Rich losses](2026-12-01_forward-v6_richlosses-phase0.md) had a different limitation, adding plausible losses to absolute predictions can easily favor the wrong structure as much as the right one. Keep the full measured K2 support and admission fixed. [39663/65](2026-12-12_discovery_path-ladder-table.md) recovers same-scan neutral differences for these exact inputs.

[Internal likelihood](../ideas/internal-loss-likelihood.md) builds on [conserved directions](../ideas/conserved-subtree-retrieval.md) and [39313 repeat](2026-12-12_discovery_yield-reader.md). One fit learns how measured transitions change the chemical state of each directed edge, once for both single and two-cut paths. Another predicts a transition independently from the shared endpoint chemistry. The latter uses a probability of a detectable internal step. With exposure r, zero opportunities means no contribution. Equivalent absence scores −r, occurrence contributes log(1+expm1(r)L)−r with learned density ratio L over witnessed intensities, alignment, orientation and hydrogen transfer. Discount products with many interpretations. Estimate exposure from effective within-scan pairs weighted by intensity and distance of the larger ion from the precursor. The absolute density ratio is discriminative and the duplicate count uses one- and two-boundary inventories as a proxy. Compare both mechanisms together at transfer and catalogue-trained offsets. Reverse directions of the measured transitions and remove them completely after fitting.

Primary complete minus repeat; also complete vs each component and orientation. FIT 70,902 four passes with legacy [38515](2026-12-12_discovery_fit-prior-exposure.md) fixed negative support only for matching prior controls. 18,038 and historical 845 supplied, 1,438 and 845 observed products and full, exposed only. Predict +.006 to .748 transfer, .784 joint, .552 historical joint. Condition only +.003, hazard +.002, reversal −.016. Predict .725 raw, .498 historical, biggest lift when absolute product coverage is low yet several distinct pairs support one loss. Duplicate payment for direct and pair evidence, plus the conditioning on true formula, could erase the raw gain. Use family simultaneous intervals.

CPU checks and plan .006 CPU-h vs .002, 1 GiB anonymous vs .47. Profile four arms B128 in 15–28 GPU-s including 8s load, 19.5GiB reserved vs 16.5 data, 3GiB anonymous vs 1.6. 4.4–5.5ms per warm train step, estimate 60 GPU-s full vs 47 lower bound. 18s issue vs ~10s prior, 8GiB reserved vs ~6, 2GiB anonymous vs 1.3. Grades .018 CPU-h vs .004 and 3GiB mapped vs .9 imports. Update from measured profile.

### 2026-12-12 · Feasibility and checks

39711 passed all 17 tests including exact Bernoulli ratio and gradients, precursor-only and single-peak cases, orientation, ties and unchanged inputs, 0.56 GiB anonymous. 39713 plan. 39717 actual B128, .228/.255/.257/.257s per 48 warm, 16.93 GiB allocated and 18.21 reserved, 1.59 GiB anonymous and 2.28 mapped. 46.0s projected replay, 60s overall, limit 88s. Transition count and kernel preserve repeated inputs per [39673/75](2026-12-12_discovery_path-ladder-table.md).
