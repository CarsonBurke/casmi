---
date: 2026-12-11
line: discovery
arm: system-composition
status: running
result: unknown
topics: eval-protocol, prior-shift, instrument-shift, retrieval-recall
code: scripts/discovery/system_composition.py
---

## 2026-12-11 · How far can composition move assembly reach?

[37178](2026-12-11_discovery_assembly-rank.md) reports 84 joint top-25 hits in 739 source-excluded queries, 24/159 natural, 38/324 deleted, 22/256 controls. [37485](2026-12-11_discovery_system-grade.md) reports 27/845 assembly hits, 13/607 members, 12/97 masked Enveda NP and 2/141 masked Enveda 180. [System shift](2026-12-11_discovery_system-shift.md) inventories the reported margins, including implied bounds from grade summaries. The [far-panel release](2026-12-11_discovery_far-panel.md) records multiple scans in 40/159, 167/324 and 139/256 source cases and no timsTOF. [Scan order](2026-12-11_v35_scan-order.md) reports 620/845 multiple scans and 496/845 timsTOF. [Donor custody](2026-12-11_discovery_system-donors.md) finds 502/845 on previously unseen deployments. Records search found no prior assembly reach standardization across these queries.

### 2026-12-11 · Before aggregate calculation

Use unweighted owner hit fractions at 25 throughout. Read only count fields in the two authenticated [published grade summaries](../../scripts/discovery/system_shift.py) a735770f and e424b96e, with the documented far-panel acquisition margins above. No per-owner outcome, score, ranking, label, new model, tuning, protected input or external comparison. The historical totals motivated this diagnostic. Treat proportions as empirical quantities in arithmetic counterfactuals, with no distributional, sampling or causal interpretation. Define the composition effect as the change in rate from the earlier sample to a counterfactual at target proportions holding earlier cell rates fixed. The residual compares the observed target rate with that counterfactual. Endpoints are sharp for the margins named in each calculation.

1. No assumed mapping from the historical strata to the source strata. Allow arbitrary mixing of the three earlier rates. Bound target reach, the maximum downward change, the smallest remaining decline, and the minimum share needing unrestricted rates to fit the observed target. Give the stronger sensitivity requiring the same bound separately in each historical stratum. Also allow either 496 instrument cases or 502 new-deployment cases unrestricted as separate count-only sensitivity bounds. Never add them.
2. Use the shared definition of a single acquisition versus several. Within each source class the number of hits with one scan is unknown. Bound these counts sharply by class size, hit and scan totals. Extreme feasible allocations yield the exact envelope when moving to the target scan proportions. Report the implied residual and witness allocations.
3. Leave the instrument absent from 37178 unrestricted. Combine acquisition count and instrument in a sensitivity with earlier single/multiple rates transferred only to non-timsTOF. Vary the missing cross-tabulation of member scans and instrument over its feasible range, using that the [published marginal check](2026-12-11_discovery_system-shift.md) finds all 238 masked owners on timsTOF. Derive how many non-timsTOF singletons can be compatible with the published member hits, and which allocations of the 84 earlier hits are required. Include a compatibility witness when one exists. Only integer counts of owners or observed source successes are allocated. Standardized hit masses can be fractional.

Expect free source-class mixtures and scan composition separately to leave at least .02 absolute reach unexplained. Expect the joint unknown-overlap sensitivity to permit the target total, requiring an extreme assignment of earlier successes to singletons. No conclusion about unobserved within-cell composition or which stage lost reach. CPU only, cpujob 2G, 2 CPUs, 22s test and 16s calculation limits. Analytic floor two JSON digests and short rational endpoint calculations, ~.05 CPU-s and .02 GiB plus test imports ~.65 CPU-s and .16 GiB. Estimate combined 1–5 CPU-s (.0014 CPU-h), .45 GiB peak RSS, under .01 CPU-h. No persistent data product.
