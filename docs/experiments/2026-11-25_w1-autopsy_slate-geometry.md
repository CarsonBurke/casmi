---
date: 2026-11-25
line: w1-autopsy
arm: slate-geometry
status: running
result: unknown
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
