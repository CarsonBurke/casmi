---
date: 2026-11-25
line: w1-autopsy
arm: slate-geometry
status: completed
result: "No-pop geometry drop costs .00184 [−.00269,+.00666] vs retrieval .07081 [+.05968,+.08193] on 2,736 W1. NP nonmember drops −.01707 vs +.11210 [.04651,.17709]. Acquisition count restores .00280 to noprov."
topics: ranker-gbdt, eval-protocol, catalogue-prior
code: scripts/w1_autopsy/slate_geometry.py, scripts/w1_autopsy/refit.py
scratch: data/tmp/w1_autopsy_20261125/slate-geometry/
---

## 2026-11-25 · Resolve the 17-column no-pop slate family

The [24-family refit](2026-11-25_w1-autopsy_family-refits.md) puts the
joint removal at .07451 W1 and .13151 NP nonmember. The partition
contains seven physical/size features (`ppm`, `abs_ppm`, `query_mass`,
`n_cands`, `n_formulas`, `formula_isomers`, `formula_share`) and nine
retrieval features (`in_library`, `formula_library`, `generated`,
`guided`, `n_routes`, `guided_sim`, `guided_routes`, `edit_kind`,
`guided_kind`). The remaining `spec_n` is acquisition count.
Fit the first two subsets alone, omit each separately from no-pop,
and restore only `spec_n` to the archived 139-column noprov model.
The latter separates residual acquisition count at fixed provenance
and geometry removal. Isolated and drop effects answer different
questions. Slate size and density reflect its historical nomination
policy even with explicit catalogue and route fields removed.

Hold the signed 351,632 W1 K128 rows, five parent-family folds,
cleared training copies, weights and 300-round deterministic recipe
fixed. Reuse the archive boosters and physical ordinals. Require
the original matrix generation. Report broad and historical copy
guards, candidate-key-disjoint analogs, NP and public nonmembers,
and C2 and C3 cells on their original denominators. Preserve the
cut's residue with the 17-column anchor and the actual standalone
read. No parameter selection by held scores.

**Prediction.** Retrieval loss exceeds geometry loss on NP nonmembers
because a query-constant size statistic cannot nominate an edit route.
Geometry may contribute .01–.04 on W1 through formula density and
mass error. Acquisition count alone should recover less than .005
from noprov. The result diagnoses incumbent input value, with no
guarantee of transfer to new slates or a neural implementation.

**Admission.** Selector stage and aggregate each use two CPUs,
2.8 GiB cap and 100 s. Expect 1–8 and 4–16 CPU-s (floors .5 and 3)
with .55–1.0 GiB peak anon (floors .2 and .45). Five exact folds
use one solver thread each and at most four simultaneous workers.
For each 7–9-column fit forecast 90–180 CPU-s (floor 65),
.75–1.45 GiB anon (floor .55), 2 GiB cap and 220 s. For each
140–149-column fit forecast 530–850 CPU-s (floor 400), 2.7–3.6 GiB
anon (floor 1.3), 4.5 GiB cap and 480 s. The floors follow the
parent exact replay and require all binned folds and 300 updates.
Zero GPU. The tests share the prior 1.5 GiB, two-CPU scope.

### 2026-11-25 · Matched removal and standalone reads

The archived no-pop reference is .57438 overall and .63326
on NP nonmembers. Positive numbers in the removal columns
are MRR@25 lost after a full fit without those fields. Each
confidence interval is paired by the archive's truth family.

| Cohort | N | Geometry alone | Retrieval alone | Geometry removal, 95% CI | Retrieval removal, 95% CI |
| --- | ---: | ---: | ---: | --- | --- |
| Broader copy guard | 2,736 | .03009 | .22409 | +.00184 [−.00269,+.00666] | +.07081 [+.05968,+.08193] |
| Historical copy guard | 2,740 | .03009 | .22416 | +.00163 [−.00300,+.00634] | +.07048 [+.05971,+.08166] |
| Donor-key-disjoint | 1,713 | .02800 | .16925 | −.00063 [−.00596,+.00470] | +.05415 [+.04324,+.06533] |
| NP nonmember | 97 | .02921 | .48284 | −.01707 [−.06521,+.02940] | +.11210 [+.04651,+.17709] |
| Public nonmember | 598 | .02937 | .18294 | +.00803 [−.00117,+.01652] | +.04301 [+.02335,+.06189] |

On public-member C2/sk=F the retrieval drop is .11561
[+.08980,+.14115] and the geometry drop .00259
[−.00835,+.01390]. The corresponding Enveda C2/sk=F
effects are .04691 [+.03181,+.06376] and −.00688
[−.01599,+.00168]. Adding acquisition count to noprov
changes .49987→.50266, +.00280 [−.00213,+.00782] overall,
and .50175→.50942, +.00768 [−.02429,+.04043] on NP
nonmembers. The three interventions use different fitted
contexts and their changes need not add to the joint drop.

The released ranker's large 17-field advantage is concentrated
in retrieval and edit-route evidence. That group contains both
catalogue metadata and spectral guidance encoded in `guided_sim`.
The fitted geometry effect is too small to explain a .03–.05 W1
advantage on this slate. This result applies to the measured
ranker's inputs after fixed nomination. It leaves the physics
of precursor acquisition and formula inference on new slates
as distinct tasks.

CPU 26141 reused the signed plan, and 26146–26150 completed
the five exact 300-round fits for 2,501.57 CPU-s total and
3.06 GiB maximum sampled anon. CPU 26160 authenticated
every score vector and emitted both guard views, using
1.36 in-scope CPU-s and .74 GiB sampled anon. CPU 26153
passed seven focused fixtures, including partition completeness.

[Signed refit and crossed-cell ledger](../../data/tmp/w1_autopsy_20261125/slate-geometry/read/read.json)
