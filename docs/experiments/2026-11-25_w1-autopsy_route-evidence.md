---
date: 2026-11-25
line: w1-autopsy
arm: route-evidence
status: running
result: unknown
topics: ranker-gbdt, generation, analogs, eval-protocol
code: scripts/w1_autopsy/route_evidence.py, scripts/w1_autopsy/refit.py
scratch: data/tmp/w1_autopsy_20261125/route-evidence/
---

## 2026-11-25 · Separate route multiplicity, best founder and library flags

The [prior count removal](2026-11-21_ranker_route-evidence-without-the-count-read.md)
measured both counts together on a CUDA 800-round family fit and
with the +2q overlay. Almost none of the NP C3 gain remained.
The [geometry refit](2026-11-25_w1-autopsy_slate-geometry.md) shows
that the nine retrieval fields account for .11210 [.04651,.17709]
on 97 NP nonmembers in the current no-pop K128 release. The two
counts have distinct generators and the old read cannot assign
their individual value beyond the 25 neighbor analog columns.

Use the exact archived W1 family folds and 300-round one-thread
fit. Fit no-pop without both count fields, keeping its four
other one-edit support descriptors, its best seed similarity,
both library fields and all spectral families. Reuse the exact
no-pop retrieval-off model and refit four add-backs, guided
count alone, NP-library count alone, both counts, and best
guided similarity alone. Each add-back starts with the same
retrieval-off feature set, retaining Morgan neighbor summaries.
Keep 351,632 physical candidate rows and the two existing copy
guards fixed. The adoption read uses paired family intervals
on W1, NP/public nonmembers, donor-key-disjoint W1 and C2/C3
cells. Record both incremental gains and any difference between
joint and separate restores. No selection by held outcomes.

`guided_routes` counts emitted one-edit rows from catalogue
seeds selected by Morgan similarity to top stage-1 structures.
`n_routes` counts rows from unguided NP-catalogue seeds. The
legacy aggregation uses standard ik14 and discards all but
the best seed ID, so repeated routes can share a founder.
`guided_sim` measures the best selected seed's Morgan match
to a stage-1 structure. These fields carry no MCS, two-edit
path or measured spectral-donor identity. Truth library
nonmembership does not imply rival library nonmembership.

**Prediction.** Removing counts costs at least .06 on NP
nonmembers. The two-count add-back recovers over half the
nine-field gain, with guided count doing more than unguided
count or best similarity alone. An additional donor audit
would have to count separately exact graph witnesses by
candidate metric key, distinct measured donor owners and
multiple edits or drawings of each owner. The archive itself
cannot identify those causes.

**Admission.** Reuse the signed no-pop geometry plan's original
matrix and recipe controls. Selector stage and aggregate use
two CPUs, 2.8 GiB cap and 110 s, forecast 1–8 CPU-s (floor .5)
and 4–18 CPU-s (floor 3), .6–1.25 GiB anon (floor .45). Five
wide fits cost 530–850 CPU-s each (floor 400), 2.8–3.6 GiB
anon (floor 1.3) and have 4.5 GiB caps and 480 s attempts.
Use at most four simultaneous folds per job, one thread per
booster, zero GPU. The previous wide exact fits measured this
recipe on the same data. Focused testing uses the previous
two-CPU, 1.5 GiB cap and a 70 s attempt.
