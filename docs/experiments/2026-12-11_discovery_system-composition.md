---
date: 2026-12-11
line: discovery
arm: system-composition
status: completed
result: "Assembly reach 84/739 to 27/845. Changing single/multi scan shares alone reaches at least 5.691% vs 3.195% observed. At least one scan cell loses ≥5.048 pp from counts alone, ≥6.884 pp with 37517 margins. Instrument overlap unresolved."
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

### 2026-12-11 · Optional published-count refinement before calculation

If system-shift publishes narrower member hit-count bounds for timsTOF and single scans, also intersect the joint sensitivity with those two intervals, treated only as necessary constraints. Use only the reported intervals. No reads of RR fields and no assertion that combining separately bounded marginals captures their full joint feasibility. Include the count-only comparison in all cases. Same overall CPU allowance.

### 2026-12-11 · First read and follow-up prediction

37528 passed 13 synthetic checks including exhaustive tiny overlap tables. 37529 reproduced 84/739 and 27/845. The arbitrary three-rate lower endpoint was .085938. The common binary scan mix lower endpoint was .056913. Allowing timsTOF unrestricted admitted some combinations, detailed below. Process .06755 CPU-s, .020 GiB RSS, .010 GiB sampled anonymous. No published intersection of acquisition count and instrument found for members. The source hit allocation by scans is unobserved.

As a post-read sensitivity, reverse the standardization on the shared binary scan partition. Apply later rates to earlier proportions and bound the largest within-group decline that is unavoidable. Enumerate later integer singleton hit totals consistent with 27 hits, then optionally intersect with 37517's reported singleton hit bounds for members [3,7] and masked [4,9]. At fixed later rates the smaller possible maximum decline occurs at an endpoint or at a nearest feasible integer to equal declines across the two cells. Predict at least .045 reach lost within one scan cell from counts alone. This is a descriptive change at coarse resolution. Same CPU limits including the follow-up and fixtures.

### 2026-12-11 · Sharp bounds on the published margins

Unweighted reach fell from 11.367% to 3.195%, a decline of 8.171 percentage points. Repeated canonical keys occupy charged positions in the earlier policy. Compact and charged assembly reach agree in 37485. Weighted RR, transfer to the board and effects on Direct are outside this calculation.

| Fixed earlier rates and permitted changes | Standardized reach | Largest decline explained, pp | Minimum remaining decline, pp |
|---|---:|---:|---:|
| Any mix of three earlier class means | 8.594–15.094% | 2.773 | 5.398 |
| Any such mix for non-timsTOF, 496 timsTOF outcomes free | 3.549–64.932% | 7.817 | .354 |
| Same with 14 hits on 238 masked timsTOF held fixed | 5.206–38.424% | 6.161 | 2.011 |
| Any such mix for recurring deployments, 502 new deployment outcomes free | 3.488–65.535% | 7.878 | .293 |
| Single and multi-scan rates, change only their shares | 5.691–17.813% | 5.675 | 2.496 |

The first row follows from the convex hull of 24/159, 38/324 and 22/256. The earlier classes describe measured catalogue availability and a control sample among selected NP-like training owners. The later member and masked labels have a different construction. Every row with class mixing assumes those coarse empirical rates still apply to the covered part of the target. No class is matched by name. In particular, even a previously seen deployment could have a lower rate than all three reported means. The timsTOF and deployment exceptions overlap and are evaluated separately.

With the target total alone, fitting 27/845 requires unrestricted rates on at least 62.819% of the population mass under that source-class model. The minimum is attained at zero reach in the unrestricted mass and 22/256 elsewhere. Requiring the same model separately within the member, masked NP and masked Enveda 180 margins raises the minimum to 67.864%. Those margins have rates 2.142%, 12.371% and 1.418%, respectively. Only masked NP lies in the earlier interval. These are mass requirements under the stipulated model. They do not measure actual population overlap.

**Shared acquisition-count partition.** In 37178 there were 393 owners with one scan and 346 with multiple, versus 225 and 620 in 37485. If h of the earlier 84 hits came from one scan, the standardized reach is [225 × h/393 + 620 × (84 − h)/346] / 845. Each earlier class has enough owners in each acquisition group to put all of its hits there, so h can range from 0 to 84. The lower endpoint has h = 84, the upper h = 0.

37542 applied the later rates at the earlier proportions as a follow-up. The unobserved later single-scan hit count z lies in 0–27. [37517](2026-12-11_discovery_system-shift.md) gives necessary limits of 3–7 member and 4–9 masked singleton hits, hence 7–16 under that refinement. These integer intervals constrain later counts using the published rank summaries. Their intersections here are outer bounds on feasibility under additional unpublished cross-tabulations.

| Allowed z | Earlier proportions, later rates | Largest composition decline, pp | Minimum decline within at least one scan group, pp | Attaining (h,z) |
|---|---:|---:|---:|---:|
| 0–27 | 2.039–6.382% | 3.186 | 5.048 | (67,27) |
| 7–16 | 3.165–4.612% | 1.417 | 6.884 | (55,16) |

The last bound minimizes the larger of h/393 − z/225 and (84 − h)/346 − (27 − z)/620 over both integer ranges. These declines are empirical. The margins do not tell which group fell more, or which unmeasured differences persist within either group.

**Unobserved instrument and scan overlap.** All 238 masked owners are on timsTOF. The 607 members include 258 timsTOF and 186 singletons. Let x count singletons among 349 non-timsTOF members. Margins alone permit 0–186. If only the non-timsTOF subset inherits earlier single/multi rates, its standardized hit count is x × h/393 + (349 − x) × (84 − h)/346. Filling the remaining member cells on timsTOF to a total of 13 requires at least 72 of the 84 earlier hits on singletons and at most 60 non-timsTOF singletons. Further imposing the reported 8–11 timsTOF member hits and 3–7 single-scan member hits leaves the following feasible integer sizes under fractional standardization.

| Earlier single-scan hits h | Non-timsTOF singletons x |
|---:|---:|
| 80 | 0–5 |
| 81 | 0–9 |
| 82 | 0–14 |
| 83 | 5–19 |
| 84 | 10–23 |

For example, put all 84 earlier hits on singletons and let x = 20. The expected non-timsTOF single-scan hit mass is 4.275, with zero on multiple scans. Assign 8.725 to the 92 multiple-scan timsTOF members and zero to the 166 singletons, preserving 13 among members. The 14 masked hits are unrestricted on timsTOF. This is an admissible allocation under the stated count constraints, with no estimate of its likelihood. More than 23 non-timsTOF singletons or fewer than 80 earlier singleton hits would rule it out along with every other refined allocation. Neither cross-tabulation is in the two grades. Marginal scan shares alone cannot explain the drop. Finer changes in cohort composition, donor support and rankings remain unresolved.

37539 passed 17 [synthetic checks](../../tests/test_discovery_system_composition.py). 37542 used .055 process CPU-s, .020 GiB peak RSS and .010 GiB sampled anonymous. The short test runs both reported .01 GB sampled anonymous, too brief for reliable peak measurement. Total observed wall under the two-CPU caps was under .01 CPU-h. [Reader](../../scripts/discovery/system_composition.py) SHA-256 `4605a4830a1eab21bcfa62e845eda11161fa66653e02a643aceb774a50271ced`. Run `scripts/host/cpujob --mem 2G --threads 2 --time-limit 16s --name discovery-system-composition -- env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.system_composition`. No retained artifacts.
