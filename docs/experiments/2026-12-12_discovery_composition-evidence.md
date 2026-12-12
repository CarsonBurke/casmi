---
date: 2026-12-12
line: discovery
arm: composition-evidence
status: running
result: unknown
topics: formula-adduct, retrieval-recall, dev-panels
code: scripts/discovery/observed_search_*.py, src/casmi/inverse/observed_search*.py
scratch: data/tmp/discovery_composition_evidence_20261212/
---

## 2026-12-12 · Restore and explain the full acquisition

Search for dimer found [historical exposure](2026-11-23_farrival_formula-adduct-misassignment.md) reporting 3,183/182,941 E180 dimer-only owners. [38673](2026-12-12_discovery_observed-search.md) measured 12/1,438 unsupported-only upstream and 26 owners without a visible formula. [38464](2026-12-12_discovery_raw-gate.md) measured perfect 20 ppm coverage on preselected TRAIN. Ppm calibration and formula likelihood searches identified [anchor ambiguity](2026-12-03_physics_ionize-and-ppm-coherence.md) and [prior formula picker](2026-11-28_ranker-union_formula-picker.md). Subformula search found the [structural shared lattice](../ideas/shared-lattice-forward.md). Apply [conditional composition evidence](../ideas/conditional-ion-lattice.md) to distinguish candidate roots, retaining all physical observations and composition hypotheses. No reserve, external data or GPU.

Before molecular grading, compare the issued monomer vocabulary with an additive accepted dimer acquisition arm and all parseable supported carriers. Recover any dimer-only inventory from exact charge, molar multiplicity and signed carrier atom deltas, preserving all owners, raw precursor values and per-scan peaks. This is a formula ablation. Do not remap the structural scorer's signed carrier vocabulary. Expect 6–8 extra owners with inventory and 5–8 true formulas recovered on the opaque 1,438, no change on 400 test and 845 history. Measure counts, cost and signed predictions independently. After separate structural issuance and permission, grade once with the custodian, reporting all observations, single and multiple precursors, full denominator, label-based ppm/other eligibility, catalogue absence and other misses without using any for admission.

Predict 625/845 historical first and 795/845 top five from a FIT-trained chemistry and product-lattice evidence head versus 539/762 raw mass times count. Predict 870/1,438 first on prospective, gain 85, top-five gain 45. Report posterior calibration among reached truths, aggregate likelihood conditional on coverage and unsupported cells separately. Preserve every hypothesis and use the signed 70,902-owner FIT only for learning. The selected FIT population may substantially misrepresent prospective tails. Compare a constrained conditional model estimating evidence beyond mass and count against the untrained physics baseline and fitted baseline lacking fragments. Include per-owner disagreements, sampling uncertainty and acquisition support.

Initial acquisition validation and lattice kernel tests 2–12 CPU-s (.0034 CPU-h), 1.0 GiB RSS / .6 anonymous vs 2s and .4 GiB imports. Extended acquisition publication and comparison 6–23 CPU-s (.0064 CPU-h), 2 GiB RSS / 1 GiB anonymous versus 38673 6.4s / .76 anonymous floor including imports and unfiltered observations. Two CPUs, 4 GiB and 52s. Register support-kernel timing, FIT projection economics and ranking contrast protocol before each material run.
