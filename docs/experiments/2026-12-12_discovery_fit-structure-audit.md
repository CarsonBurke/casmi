---
date: 2026-12-12
line: discovery
arm: fit-structure-audit
status: completed
result: "39546, TRAIN on 70,902 owners. Every direct-only draw matched across 54,003,408 comparisons, zero direct positives sampled. 15,885 held answers in 104,348 comparisons."
topics: training-recipe, inverse, eval-protocol
code: scripts/discovery/fit_structure_audit.py, tests/test_discovery_fit_structure_audit.py
---

## 2026-12-12 · Reconstruct the negative evidence independently of each scoring fold

Search for fit-structure, 38539 and rotation found [38515](2026-12-12_discovery_rel-oof.md), [38214](2026-12-11_discovery_rotation-support.md) and [39469](2026-12-12_discovery_fit-prior-exposure.md). The earlier schedule excluded answers of scoring families even though those families were not direct training positives. Reconstruct the replacement schedule under the original formula-specific uniform draws and rotations, independently from the actual trainer. Use only signed FIT assignments, physical representatives and FIT-only answers. Use each route's direct positive identities as the sole exclusion input to the reconstruction. Check physical slot sets, literal pass order, formula-specific corrections, no contact with a direct positive, complete counts, and the effect of perturbing non-donor labels. Validate all owners by matching each formula and its owner assignment once.

Predict the direct-only counterfactual of 39469 exactly. Route 0 trains on 35,626 owners and contacts 7,958 scored answers. Route 1 trains on 35,276 owners and contacts 7,927 scored answers. Total 54,003,408 query-negative comparisons in 24 passes, including 104,348 appearances of held answers. These are unlabelled catalogue negatives for the producer, never supervised as positives. No predicted score from these counts.

Fixtures via cpujob, 2 CPUs 3 GiB 18s, 1–4 CPU-s against ~1.6s imports and .45 GiB anonymous. Complete check via cpujob, 2 CPUs 4 GiB 32s, forecast 8–15 CPU-s and 1.8 GiB RSS / 1.1 GiB anonymous. Lower bound ~4 CPU-s and .7 GiB against 39469's 7.28 CPU-s and 1.275 GiB peak RSS. The read needs only the donor roster and small schedule and address arrays. No fingerprint matrix or 361 million prices. Zero GPU. No model or menu release from this diagnostic.

## 2026-12-12 · Exact reconstruction

39520 passed 16 [fixtures](../../tests/test_discovery_fit_structure_audit.py), including wraparound, held-only formulas, altered held witnesses and corrupted per-pass order. 39546 [checked](../../scripts/discovery/fit_structure_audit.py) the [39539 support](../../data/tmp/discovery_fit_structure_20261212/bank/receipt.json) `472c449a0ba29a8c94e01712fc39e4bdd4a569e979028f946c0453ad789cbb3b`. The verifier constructed the entire small interval of physical representatives for each training formula, deleted only direct witnesses and drew actual positions with the declared formula seeds. No use of the production rank compression, permutation maps or sampler in reconstructing expected negatives. It checked owner identity, direct role and witness digests, roster groups, correction, draw count, per-epoch candidate order, padding and complete consumption.

| Producer | Owners | Active formulas | Direct catalogue answers | Distinct negatives | Comparisons | Held answers touched | Held comparisons |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35,626 | 12,631 | 34,743 | 7,070,358 | 27,126,240 | 7,958 | 52,864 |
| 1 | 35,276 | 12,493 | 34,369 | 7,001,748 | 26,877,168 | 7,927 | 51,484 |

All 25,124 active producer/formula schedules matched. Zero contact with a direct positive. Map digests `589094b8ba6e23340b9f672a3c257f6c26342b086dd57ae3ad25a9a934f001a3` and `37b2dd3d2e00a47a6a0c8ed393ef9727fb185acae58985e5e61f41b421f42bb5`. The [producer](../../scripts/discovery/fit_structure_bank.py) authenticates the full FIT witness ledger then passes only each direct role's owner IDs and witness slots into the sampler. The auditor inspected held answers only to count contact after verifying the corresponding draw. This establishes independence of actual negative selection from held answers conditional on the catalogue and assignment. It does not establish any particular score effect.

39520 used 1.91 pytest seconds and .51 GB sampled anonymous. 39546 used 5.207 process CPU-s, 1.059 GiB peak RSS and .544 GiB sampled anonymous. Both completed below budget.
