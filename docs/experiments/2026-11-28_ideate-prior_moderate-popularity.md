---
date: 2026-11-28
line: ideate-prior
arm: moderate-popularity
status: completed
result: "Exact half-triangle popularity Δ W1 −.02600 [−.03417,−.01760], H1 issued +.02686 [.00883,.04551], NP500 issued −.04988 [−.06570,−.03524]. H1 saturating control +.02964; no falling-tail benefit."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Separate popularity of a named isomer from the extreme tail

The [issued H1 analysis](2026-11-28_ideate-prior_issued-transfer.md) gains from formula-local popularity. [Clipping the same legacy tree inputs](2026-11-28_ideate-prior_fixed-counterfactual-cap.md) also improves exact H1 native order, while losing on W1. Four possible explanations are a moderate-literature reliability band, severe standards-panel selection, conflation of patent and article counts, and disproportionate representation of high-popularity structures through exact tautomer aliases. Test the first with a fixed concave score, using NP500 counts from admitted public metadata for a needed external check.

Use the capped composite P from the primary fixed-shelf replay, with maximum 11.5. Before observing outcomes, favor moderate popularity with a triangular cue rising from zero at P=0 to one at P=4 then falling linearly to zero at P=11.5. Compare against the original monotone absolute and formula-local percentile cues, and a simple saturation at P=4. Use the same fourfold inverse-rank odds transform, exact issued formula positions on H1 and NP500, and signed Stage-2 W1 positions as a separate scope. Project counts for exact NP500 issued native candidate drawing keys from the existing mass-sorted structure database. Use its signed isomer-store map as an indexed lookup, retain rows only when database and native ordinary keys agree, and do not attribute PubChem counts to unsupported generated slots. Known zero counts and missing counts remain distinct. Leave unmatched keys unmoved. Compare between the same supported sets for all cue curves. On W1 report original valid counts and truth ranks in P<4, 4–8, above 8 with the C3 transfer sensitivity. H1 and NP500 give stronger assay checks than choosing a threshold on W1. This candidate proxy has no privileged vendor or deposition feature.

**Before scoring.** H1 moderate cue might preserve some of the local popularity gain. I predict positive lower interval on at most one panel (P=.75) and a W1 class-mix delta below +.01 (P=.8). A monotone ranking that merely has a different dose is not fresh evidence. Advance a band-pass idea only if it beats the monotone scope controls on two panels with a paired positive interval and no strong third-panel reversal. Treat harvested H1 as hypothesis generation and NP500 as the important untouched dose test.

Estimate 20–90 scoped CPU-s, analytic floor ~12 s for indexed row-group projections and hashing plus native score/key reads, <1.9 GB anon, floor .6. Queue at priority 2 two CPUs and 2.5 GiB cap. No fits, GPU, H2 data or third-party model weights.

### 2026-11-28 · Read

| Popularity cue | W1 native class mix [95%] | H1 exact issued [95%] | NP500 exact issued [95%] |
| --- | ---: | ---: | ---: |
| Peak at moderate P, falling for high P | −.02600 [−.03417,−.01760] | +.02686 [+.00883,+.04551] | −.04988 [−.06570,−.03524] |
| Monotone saturation at P=4 | −.01084 [−.01757,−.00373] | +.02964 [+.01501,+.04668] | −.00314 [−.00986,+.00270] |
| Absolute | −.00018 [−.00364,+.00351] | −.00516 [−.01421,+.00077] | −.00147 [−.00401,+.00014] |
| Formula-local percentile over supported keys | −.01123 [−.01630,−.00666] | +.02267 [+.00732,+.03874] | −.01397 [−.02276,−.00641] |

The falling tail costs .01517 W1 and .04674 NP500 versus saturation. H1's estimate for the same contrast is −.00278 [−.01261,+.00360]. The high-P truth cohort loses .11011 across 245 reached W1 queries and .18261 across 134 NP500 queries with matched counts. Medium-P cohorts do improve on both, a truth-derived grouping that cannot decide the action. H1 gains mostly on its 91 low-P matched truths. The direction supports a stronger rise at weak counts followed by saturation on H1 standards, and rejects an extreme-popularity penalty as a portable correction. Both preregistered outcomes held. The NP500 selection includes exact formula/key-linked public counts for 447 of 480 reached truths. Unmatched keys keep original positions, also in the monotone controls. W1 native and issued external scopes differ, as do populations.

Failure locus: data. The plateau is selected strongly by H1. NP500 and mixed W1 have different low-population conditional effects, and the shape of the desired prior does not follow from H1 alone.

Job 29935 used 10.79 scoped CPU-s and 1.49 GB anon. It indexed the original database in registered row groups, with no full candidate or SMILES scan. No model fit or GPU.

[Code](../../data/tmp/ideate_prior_20261128/moderate_pop.py) · [Bound replay](../../data/tmp/ideate_prior_20261128/moderate-pop.json)
