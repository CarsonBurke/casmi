---
date: 2026-12-12
line: discovery
arm: fit-structure-audit
status: running
result: unknown
topics: training-recipe, inverse, eval-protocol
code: scripts/discovery/fit_structure_audit.py, tests/test_discovery_fit_structure_audit.py
---

## 2026-12-12 · Reconstruct the negative evidence independently of each scoring fold

Search for fit-structure, 38539 and rotation found [38515](2026-12-12_discovery_rel-oof.md), [38214](2026-12-11_discovery_rotation-support.md) and [39469](2026-12-12_discovery_fit-prior-exposure.md). The earlier schedule excluded answers of scoring families even though those families were not direct training positives. Reconstruct the replacement schedule under the original formula-specific uniform draws and rotations, independently from the actual trainer. Use only signed FIT assignments, physical representatives and FIT-only answers. Use each route's direct positive identities as the sole exclusion input to the reconstruction. Check physical slot sets, literal pass order, formula-specific corrections, no contact with a direct positive, complete counts, and the effect of perturbing non-donor labels. Validate all owners by matching each formula and its owner assignment once.

Predict the direct-only counterfactual of 39469 exactly. Route 0 trains on 35,626 owners and contacts 7,958 scored answers. Route 1 trains on 35,276 owners and contacts 7,927 scored answers. Total 54,003,408 query-negative comparisons in 24 passes, including 104,348 appearances of held answers. These are unlabelled catalogue negatives for the producer, never supervised as positives. No predicted score from these counts.

Fixtures via cpujob, 2 CPUs 3 GiB 18s, 1–4 CPU-s against ~1.6s imports and .45 GiB anonymous. Complete check via cpujob, 2 CPUs 4 GiB 32s, forecast 8–15 CPU-s and 1.8 GiB RSS / 1.1 GiB anonymous. Lower bound ~4 CPU-s and .7 GiB against 39469's 7.28 CPU-s and 1.275 GiB peak RSS. The read needs only the donor roster and small schedule and address arrays. No fingerprint matrix or 361 million prices. Zero GPU. No model or menu release from this diagnostic.
