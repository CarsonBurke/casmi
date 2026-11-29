---
date: 2026-11-28
line: ideate-reach
arm: whole-roster-graph-bounds
status: completed
result: "Full 320,401-graph bound certifies 108/193 V5 K48 z_np misses, 103/174 V5 and MSG misses, and 165/416 W1 C3 historical parent misses globally beyond six drawn-graph changes."
topics: c3-absent-truth, retrieval-recall, editsearch-guided
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before read

The [original admitted-donor screen](2026-11-28_ideate-reach_admitted-np-support.md)
certified 177/193 V5 z_np misses beyond six changes inside four Morgan
neighbours, while giving no all-roster exclusions by composition only.
The [W1 coupling screen](2026-11-28_specworld_w1-c3-seed-distance.md) used a
different, fixed parent+analogue source. Compute a tighter whole-roster
lower bound from graph invariants, independent of analogue rank.

Reuse the same 320,401 frozen NP role rows and their shared drawn-graph
records. Freeze composition as the element-preserving unmatched atom cost.
For each element, cancel equal hydrogen-count labels, then count the
larger of positive and negative residuals. Omit zero states, which is
equivalent to padding the smaller graph with zero-labelled atoms and
matching the charged counts. Do the same independently for formal charge.
For each unordered pair of element types, cancel equal bond orders and count
the larger remaining side, because a change can relabel one order or
add/drop a bond. Sum these independent variable lower bounds. For any
missing graph use composition alone. The count cannot certify an upper
witness. Stratify by the same z_np V5 K48 and W1 C3 historical parent
miss sets. Before measuring the cohort, check sparse arithmetic against a
dense count control and upper-bound witnesses for shared cached example
graphs.

Predict at least 10 but fewer than 60 of the 193 z_np misses newly certified
globally beyond six, and an order-of-magnitude median reduction in retained
donors compared with composition-only prefiltering. Reopen admitted local
repair only if a later upper-witness search finds ≥25 exact ≤6-change
paths beyond V5/MSG. The unqualified local-repair board P(+.01) remains
4%. This step may instead improve the characterization and certify when
the proposed local route is physically impossible. It does not count
truth-index retrieval as candidate reach.

Forecast 35–210 CPU-s, minimum ~20 CPU-s to pull shared graph coordinates
and compare the two finite cohorts to all feasible compositions. Preprocess
once per cached graph, apply early termination on composition, prune sparse
histogram loops as soon as cost exceeds the cutoff, and use two CPUs.
Predict 1.0–2.0 GiB anon, 4 GiB cap for mapped reads and 240s limit. No fit.

### Independent arithmetic and source binding checks before interpreting the census

Review confirmed the categorical cost in the legacy drawn-graph gauge.
Verify the unsigned atom vectors against signed arithmetic across all
single-element counts 0–128 in both argument orders. Verify exact current
IsomerStore metadata against the NP role receipt and check that truth
graph and fingerprint lookups have no missing or invalid row IDs.
This check does not change graph scores or the cutoff. A missing or changed
coordinate blocks the aggregate read. Estimate 4–15 CPU-s, at most 1 GiB
anon; queue one CPU. Tautomers and alternative charged drawings remain
outside this exact drawn-graph definition.

### Signed-count dispatch correction

The independent check failed on unsigned subtraction in the first
implementation. Discard CPU 29928's distances and frontier counts.
Widen both atom counts before subtraction using NumPy's explicit
signed type inside the Numba kernel. Also validate all row IDs and
require the original source role's exact IsomerStore metadata digest
before indexing. Rerun the independent check before the census. The
same bounds, candidate roster and statistical gates apply. The invalid
run spent about one CPU-minute and reached the file-cache cap, so
keep its cap rather than increasing shared admission.

### 2026-11-28 · Result

CPU 29933 passed 16,641 signed arithmetic controls and bound all 943
truth graph/fingerprint identifiers to the exact role-approved backing
metadata. The 12 dense/sparse controls and known witness upper checks
agree. All 320,401 admitted coordinates and 943 truth drawings have
native graphs. The exact scope is the stored aromatic, as-drawn graph
with element-preserving coupling. Alternate tautomers need a separate
certificate.

| Cohort | n | Globally >2 | >4 | >6 | Median donors after atom / bond / full bound at six |
|---|---:|---:|---:|---:|---:|
| z_np | 204 | 188 | 156 | 116 | 25,994 / 51 / 0 |
| z_np V5 K48 misses | 193 | 177 | 146 | 108 | 23,101 / 51 / 0 |
| z_np V5 and MSG misses | 174 | 159 | 136 | 103 | 22,489 / 43.5 / 0 |
| W1 disjoint C3 | 739 | 566 | 370 | 226 | 34,229 / 93 / 4 |
| W1 disjoint C3 historical parent misses | 416 | 373 | 261 | 165 | 33,745 / 43 / 2 |

The reduction forecast passes. The 108 exclusions among z_np V5 misses
exceed the predicted upper count of 59. A conservative bound still leaves
85 of 193 z_np V5 misses possibly within six, and 71 when excluding MSG
hits. None of these unexcluded cases is claimed reachable. The largest
retained set per query is 483 in z_np and 1,470 in W1. W1 omission remains
historical simulation. The bound distinguishes real source exclusions
from ranking errors, without qualifying an admitted analogue for serving.

The corrected check used 4.23 CPU-s and .662 GiB anon. The full census
used 30.65 CPU-s including the preceding verification in the shared
cgroup, .912 GiB anon and 3.80 GiB including mapped pages. The registered
scratch receipts are `whole-graph-bounds-check.json` and
`whole-graph-bounds.json`; the latter binds `whole-graph-bounds.parquet`.

Failure locus: inputs for the certified-far cases
