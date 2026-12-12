---
date: 2026-12-12
line: discovery
arm: acquisition-hazard
status: running
result: unknown
topics: architecture, inverse, training-recipe, dev-panels
code: src/casmi/inverse/acquisition_hazard.py, scripts/discovery/acquisition_hazard_fit.py
scratch: data/tmp/discovery_acquisition_hazard_20261212/
---

## 2026-12-12 · Which scan expects which products?

Search for acquisition-conditioned, scan condition, energy-dependent, multiple scans and point process found [33655](2026-12-06_specworld_neural-specfit-v1.md), [Forward v5](2026-11-29_forward-v5_physics-v2.md), [ion observations](../reports/opt-ions-2026-12-12.md), [the v33 molecular analysis](../molecular-inference-2026-12-11.md), [38852](2026-12-12_discovery_cleavage-reader.md) and [39313](2026-12-12_discovery_yield-reader.md). The current competing physical reader uses polarity, mass errors, collision energy and carrier for detected ions. Its total foreground rate on any drawing is identical for two measurements at different energies. Each peak is scored against the same catalogue of opportunities. A correct structure explaining one scan can pay a large penalty for not producing these same ions under another condition. The approximation also affects background likelihood across competing formulas.

[Acquisition hazard](../ideas/acquisition-hazard.md). Fit a common mixture of eight nonnegative fragmentation regimes. Each regime specifies oriented rates for the primary sites and propensities for each pair of bonds. The rate at any pair is a product within regime. Pool the outer product and remove diagonal as in [39151](2026-12-12_discovery_path-reader.md). Each assigned ion receives the mixture of its acquisition, as does the opportunity term, with no conditioning on whether the candidate explained this ion. Compare metadata only, metadata plus measured scan summary, and mixing all scan regimes before application (eliminates which acquisition saw which chemical explanations). A fourth arm learns full scan regimes with public offsets. Remove context after fitting by replacing every regime mixture with a uniform one. All-zero rate modulation on initialization. Use the earlier repeat checkpoint as a fixed comparison. Primary scan vs repeat. Check calibration, RR both offsets with family simultaneous limits, multi-polarity or multi-acquisition, heavy and low-density molecules. Keep 70,902 FIT × 4 passes, 18,038 supplied and 845 historical, and raw full/products as 1,438 and 845. Same conditional training limitation including [38515 negative support](2026-12-12_discovery_fit-prior-exposure.md). No claims about protected evaluation.

Prediction scan .752 supplied transfer (+.010 vs .741944), .786 joint. Bundle .746, metadata .749. Historical joint .55, raw .728 vs .719 and .503 vs .487, +.017 on multi-scan and near zero on single from conditioning on scan membership. Expect the extra information to be most useful for high-energy collisions with clear precursor depletion and on molecules with redundant theoretical products. Risks include unreliable collision energy across instruments, selection of only the 96 most intense ions in the bundle and a model relying on which instrument made a scan. Reject if scan vs bundle cannot distinguish the dedicated chemical response on raw and supplied roles.

Budget .007 CPU-h fixtures vs .002 imports, .9 GiB anonymous vs .45. Actual B128 profile on all arms 20–37 GPU-s, 18GiB reserved vs ~14.8 GiB inputs, 2.5 GiB anonymous vs 1.4 and 3.1 GiB mapped. 8-channel mixed reductions use no matrix over scans × all candidate edges. Predict ~6 ms per training step, minimum 3.7 ms plus .9 ms for larger response. Four arms ~68 GPU-s vs 49 minimum including authenticated load. Issuance ~18s GPU vs 11s previous, 8 GiB device ~2 GiB anonymous. Both role grades .015 CPU-h vs .004 with 3 GiB mapped against .8 import floor.
