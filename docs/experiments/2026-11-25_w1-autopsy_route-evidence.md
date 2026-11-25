---
date: 2026-11-25
line: w1-autopsy
arm: route-evidence
status: completed
result: "On 97 W1 NP nonmembers, guided one-operation count restores .09102 [.03540,.14922] of .11210 retrieval lift with Morgan inputs preserved. NP count +.01705, both +.08198, best seed similarity −.02887. Removing both counts costs .12804 [.07397,.18315]."
topics: ranker-gbdt, generation, analogs, eval-protocol
code: scripts/w1_autopsy/route_evidence.py, scripts/w1_autopsy/refit.py, scripts/w1_autopsy/route_read.py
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

The final read also projects three raw matrix columns for
the 97 target bags. Count truth and rival `in_library` flags
and archived count ≥1, ≥2 and ≥4. This diagnoses the actual
candidate roles and count incidence using the already bound
ordinals. It adds one narrow matrix gather to the original
aggregate allocation.

### 2026-11-25 · Matched count intervention results

Five 300-round family-OOF fits preserve the original 351,632
K128 rows, exact metric-key support, recipe and 25 neighbor
analog features. Add-backs are gains versus the original
retrieval-off fit. Drop effects are losses relative to full
no-pop. Each contrast refits the decision trees, so the effects
can overlap. All intervals are paired by truth family.

| Cohort | N | Drop all retrieval | Drop both counts | Add guided count | Add NP count | Add both counts | Add best seed similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall broad guard | 2,736 | +.07081 | +.03971 | +.03620 | +.02875 | +.05155 | +.01408 |
| Overall historical guard | 2,740 | +.07048 | +.03921 | +.03603 | +.02867 | +.05143 | +.01398 |
| Donor-key-disjoint | 1,713 | +.05415 | +.02144 | +.03151 | +.02032 | +.04312 | +.01883 |
| NP nonmember C3 | 97 | +.11210 | +.12804 | +.09102 | +.01705 | +.08198 | −.02887 |
| Public nonmember | 598 | +.04301 | +.05220 | +.03726 | +.01440 | +.03621 | −.00948 |
| All C3 | 1,141 | +.03098 | +.03857 | +.02627 | +.00911 | +.02393 | −.00797 |

On NP nonmembers the retrieval-off anchor is .52116 and
guided-count-only restore is .61217, +.09102
[+.03540,+.14922]. The corresponding NP count restore has
[−.02515,+.05684], and the best-seed similarity restore has
[−.06630,+.00656]. Both counts restore .08198
[+.02622,+.14453], with a paired .00903 reduction versus
guided count alone [−.05107,+.03476]. Removing both counts
with presence flags and best similarity still available
costs .12804 [+.07397,+.18315]. The count is much more useful
than the best seed's Morgan similarity on this cohort.

The ordering is regime-dependent. Public-member C2/sk=F
recovers .06636 [.04303,.08649] from the unguided NP count
and .03589 [.01435,.05665] from guided count. Enveda C2/sk=F
recovers .04465 [.03143,.05931] from best seed similarity
and .03683 [.02260,.05156] from guided count. Neither
regime contradicts the much stronger guided count evidence
on C3 nonmembers.

All 92 supported NP nonmember truths have `in_library=0`.
There are 751 library-flagged rival rows across 92 of the
97 bags. Guided count ≥1, ≥2 and ≥4 occurs on 85, 75 and 59
of 92 truth rows and on 8,905, 3,133 and 952 of 12,324 rival
rows. The corresponding truth counts for unguided NP are
75, 66 and 44. That density separation is consistent with
the refit gains. It cannot identify how many historical
founder keys, scaffolds or repeated paths make each count.

The direct measured [donor-edit test](2026-11-25_w1-autopsy_donor-edit-alignment.md)
is a different source of evidence. Two distinct measured
donors confirm only seven truths, far below archived guided
count ≥2 on 75. The two-owner graph feature has an exploratory
lift over max Flash × Morgan and a smaller uncertain lift over
Flash⁴-weighted Morgan. For a donor readout, separate exact
one-operation agreement and its distinct-owner strength from
the broader Stage-1-conditioned catalogue founder count. A
single best similarity, general MCS or two-step reach has no
demonstrated claim to the counted gain. Catalogue founder
counts also depend on the scope and density of the archive.

CPU 26173–26177 used 4,388.28 in-scope CPU-s total and
3.18 GiB maximum anon. CPU 26203 consumed 1.72 CPU-s with
.75 GiB sampled anon and authenticated both archive guards.
The wider shared host lease increased several fits' elapsed
time while the original resource caps held. All work was CPU.

[Signed add-back and cell ledger](../../data/tmp/w1_autopsy_20261125/route-evidence/read/comparison.json)
