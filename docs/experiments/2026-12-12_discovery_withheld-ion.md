---
date: 2026-12-12
line: discovery
arm: withheld-ion
status: running
result: unknown
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/withheld_ion.py, scripts/discovery/withheld_ion_fit.py
scratch: data/tmp/discovery_withheld_ion_20261212/
---

## 2026-12-12 · Can the evidence at another peak license a path?

Search for peak-pair-triangles, posterior-award, triangle relation, belief propagation found [the physical proposal](../ideas/peak-pair-triangles.md), [38488](2026-12-12_discovery_objective-audit.md), [the Protenix analysis](../protenix-review-2026-12-11.md), [V35 relations](2026-12-11_v35_relation.md) and [39199](2026-12-12_discovery_path-reader.md). The last showed +.00105 [−.00065,.00275] from inheriting primary posterior state at a second boundary. It left all two-boundary alternatives without influence on their siblings or the choice of primary bond. The conditional repeat model ([39313](2026-12-12_discovery_yield-reader.md)) is the reusable control for this extension.

[Withheld ion](../ideas/withheld-ion.md) builds a sparse relation between any two observed products through the molecular graph. Compose messages after forming a common posterior across K1, K2 and background. Update the energy of a path using signed moments of the difference between its observed ion and other observations that implicate either endpoint or its opposite. For the new channel, every alternative origin of the same observation gives zero direct message. The frozen construction of the lower K1 likelihood does not itself have that property. As a control, reroute interactions between all products on the candidate, ignoring whether their implicated bonds agree. Train this global control, full topology and an equal-capacity topology with [posterior award](../ideas/posterior-award.md) added at .02 or .10 probability smoothing on the full presented conditional menu. Do not assign missed owners a fake ranking. The conditional order gradient is still zero there. Freeze the numerical evaluator and compare each model in its own right at both fixed offsets. Erase the message in the topology fit.

Predict .744 global, .751 topology on 18,038 supplied vs repeat .74194. .02 award .747 and .10 .753, lower NLL under plain likelihood. Forecast +.008 same-coverage AUC and +.012 assignment on the 160 exact primary aliases from the topology, near zero if chemistry puts the same peaks on both rivals. Primary comparison topology vs repeat with family intervals over all contrasts on the supplied panel. Separately raw products .730 topology vs .71921, historical .495 vs .48724. No inference about private or public scoring.

Budget .006 CPU-h unit checks and plan vs .002 minimum, .8 GiB anonymous vs .45 imports. One mass competition and a shared endpoint moment table instead of a quadratic peak-pair product. Real profile 3 × 2 axes, 128 owners × 128 positions, four arms, 33–52 GPU-s, minimum ~20s signed load and 3.7ms prior reader plus ~2ms per step for additional reads and reductions. Full 8,864 steps forecast 111–166 GPU-s, minimum ~71s. Host 8 GiB mapped, 2.6 anonymous vs 1.5, device 21 GiB vs 15 inputs, revise after measurement. Issuance ~22s vs 14s for previous trial, 7GiB reserved and 2GiB anonymous, role replication .012 CPU-h vs .005, 3GiB RSS vs .8 import floor. Exposed grades only.

### 2026-12-12 · Causal and computational checks

39412 passed 33 fixtures including a direct quadratic oracle over every pair on an ambiguous network, forward and adjoints, a single peak with four possible routes, exact equality to baseline at initialization, null gradients on padding and missing labels, and real smooth posterior action gradients. 39415 plan. 39418 actual four-arm profile on 96 steps each, 6.975s verified staging (four vCPUs, [39379](2026-12-12_discovery_path-load.md)), 2.43 GiB mapped and 1.75 anonymous, device 18.45 reserved and 15.88 allocated. Warm 48-step times .426s/.495s/.508s/.508s imply 89.4s updates plus ~14s staging and overhead, cap 152s including shared work. Use fused row operations and the checked staged path as profiled.
