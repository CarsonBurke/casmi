---
date: 2026-12-11
line: discovery
arm: isomer-exchange
status: completed
result: "TRAIN ≥.65 measured isomers, 438 pairs. Catalogue assigned 313/438 (.715 [.669,.762]), both correct 118/438 (.269 [.226,.312]). Matched complete bundles 126/169 vs 46/169. Only 72/10,340 top errors have a ≥.65 complete reciprocal."
topics: inverse, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/isomer_exchange.py
scratch: data/tmp/discovery_isomer_exchange_20261211/
---

## 2026-12-11 · Can the inverse assign measured isomers after additive preferences cancel?

The [Protenix analysis](../protenix-review-2026-12-11.md) asks whether the
observation changes the answer between two same-formula alternatives.
[37807](2026-12-11_discovery_reciprocal-grade.md) found 21/22 correct
assignments versus 13/22 correct on both rows for one V5 writer on a
different population. [36550](2026-12-11_v33_reciprocal-score.md) saw
31/35 versus 22/35 on a physical score. [38066](2026-12-11_discovery_isomer-grade.md)
found catalogue RR@25 .52845 but nearest ≥.80 win .58866 and an
aggregate within-formula permutation effect. No reciprocal census found
for these frozen inverse tapes. This read addresses a mechanism and
coverage on exposed TRAIN development. No reserved data, external queries,
new fitting, selection, submission or projected leaderboard gain.

### Predictions and protocol before the census

Use every unordered pair of distinct measured owners at a common recorded
formula in the 18,038 TRAIN fold-0 receivers, retaining counts of missing
representatives before requiring that both answers are supported. Same
physical catalogue drawings as 38066. Use the exact signed 38041 Morgan-2
similarity ledger for ≥.65 and ≥.80. The score-independent primary set is
all covered pairs ≥.65. Count pairs and unique owner, formula and family
support. Include the full pool and ≥.80. Count the overlap with actual
strict catalogue first-choice errors only after the census and only as a
coverage diagnostic. Do not use errors for estimates of discrimination.

Match complete observed acquisition bundles as multisets of library,
known instrument domain, resolution, polarity, adduct and recorded
collision-energy vector. Require known positive energies for the strict
match. Distinguish the much looser test of sharing at least one such scan.
Also stratify by equal source and instrument/adduct multiset without
requiring energies, and by equal numbers of physical scans. These are
recorded acquisition conditions, without lab ID, instrument serial, full
protocol or randomized assignment. No peak modifications or rescoring.

For owners A and B, let u be the score of A minus B on A's observations
and v the score of B minus A on B's. Primary outcome for 38064 catalogue
is agreement with the correct assignment, one for u + v positive and
half for a tie. Also report the stricter u and v both positive, directional
wins, both wrong, tied or same winner, mean absolute intercept and median
exchange. Exact subtraction in float64 on issued FP32 scores preserves
the additive cancellation. Include direct competition-tolerance sensitivity.
Compare 38008 joint and 38064 contrast on identical pairs. Retain the
38008 fingerprint control. Outcomes are conditional on true formula.

Treat formulas with many owners as possible sources of concentration.
Report equal formula weighting and a reproducible greedy family-disjoint
subset in addition to pair weighting. For each stratum join pairs through
either endpoint's merged family transitively. Report the number, effective
number and largest share of components. Only give 4,096-draw whole-component
paired percentile intervals with ≥20 effective components. Few high-similarity
pairs or dominant components limit inference. The intervals condition on
the models and observed population.

Secondary privileged counterfactual on formulas with at least three owners.
Take the mean preference for A over B on all OTHER measured owners' bundles
at this same formula, excluding the two endpoints. Subtract it from u and
add it to v. This preserves assignment while testing whether a preference
on the other bundles predicts a same-winner error. Count changes to both
directions. Restrict donors to the same instrument/source/adduct bundle
signature in a matched sensitivity. Compare preference alignment with
which owner had more scans as an acquisition-frequency proxy. Training
frequencies of the held identities cannot be inferred from scan counts.
This probe requires other labeled owners at their true formula, so it is
not deployable. It fits no parameter.

Forecast 25k–85k covered pairs, 600–2,400 ≥.65, 100–450 ≥.80, and
10–35% matching all recorded conditions at ≥.65. Catalogue assignment
.94 overall, .82 at ≥.65, .72 at ≥.80. Strict both correct .74, .54,
.39 respectively. I predict ≥.10 assignment versus both gap at ≥.65,
and at least .03 gain in both at ≥.65 under the privileged correction.
Expect fewer than 10% of all strict first-choice errors to admit a
measured reciprocal and fewer than 2% to do so at ≥.65 with full matching.

### Compute declaration

Reuse 38041 sparse signed close-edge ledger. No new fingerprint lookup
or pass over the 23.94 GB expansion, just authenticated mapping and
ordinal arithmetic. Sequentially authenticate both two-row score tapes,
extract only the small receiver-by-measured-answer submatrices and release
pages. Use signed physical metadata for only these TRAIN rows.
Tests via cpujob 2 CPUs 3G 30s, predicted 2–6 CPU-s, .65 GiB RSS, import
floor 1.5 CPU-s/.40 GiB. Analysis via cpujob 2 CPUs 4G 43s, expected
5–17 CPU-s (.0047 CPU-h), 1.55 GiB RSS/.72 GiB anonymous. Approximate
floor 3 CPU-s and 1.2 GiB RSS for torch/scipy imports, signed 1.41 GB
reads, identity checks and small reductions. No GPU. Store aggregate
report, hashes and usage only. Grant .04 CPU-h total.

### 2026-12-11 · Before opening pair scores

38120 passed six fixtures covering exact acquisition matching, unknown
energies, missing candidates, sparse similarity symmetry, assignment and
additive cancellation, no self-inclusion in the donor probe, transitive
dependence and the separate first-error overlap. Measured .45 GiB anonymous,
1.74 s pytest. Add nearest-rival coverage counts at both thresholds including
ties and mutual pairs. Uncertainty covers the uncentered contrasts only.
The privileged sensitivity can share donor observations beyond endpoint
families. Treat its counts as descriptive. Recheck the same fixtures
under the original test allocation before census.

### 2026-12-11 · Measured exchange

[38122 aggregate](../../data/tmp/discovery_isomer_exchange_20261211/report.json)
SHA256 d87c5a6be64f853c1f02f944ab504c011380489bc857f158c32e810c885a8f4d.
The [reader](../../scripts/discovery/isomer_exchange.py) 20d3e5a2
verified the 106,004 recorded scans, their TRAIN roles, owner keys,
energy vectors, formula geometry and control receipts. It fixed every
pair and stratum before opening the issued tapes. There were 42,765
same-formula pairs, 2,337 with one missing answer and 33 with both
missing. The 40,395 remaining pairs cover 12,376 owners in 3,015 formulas.

| Pair population | Pairs | Owners | Components | Assignment | Both correct | Same winner | Correct assignment among same winners |
|---|---:|---:|---:|---:|---:|---:|---:|
| All covered | 40,395 | 12,376 | 704 | .99436 | .96121 | 1,530 | 1,339 |
| All with equivalent bundles | 5,630 | 4,411 | 646 | .98845 | .95062 | 271 | 213 |
| ≥.65 | 438 | 804 | 318 | .71461 | .26941 | 304 | 195 |
| ≥.65 with one or more shared scan conditions | 376 | 697 | 290 | .72606 | .26330 | 265 | 174 |
| ≥.65 with equivalent bundles | 169 | 326 | 150 | .74556 | .27219 | 121 | 80 |
| ≥.80 | 47 | 93 | 45 | .70213 | .29787 | 30 | 19 |
| ≥.80 with equivalent bundles | 18 | 35 | 17 | .66667 | .27778 | 13 | 7 |

At ≥.65 the catalogue model assigned 313 pairs correctly, component
bootstrap [.66909,.76226]. It chose correctly in both directions on
118 pairs [.22573,.31160]. On 16 pairs it was wrong both ways. The
remaining 304 favored the same candidate on both observations. Of those,
195 gave that candidate the larger advantage on its own observation.
This accounts for the entire .44521 gap [.40199,.49396]. There were
no ties, and competition tolerance did not change strict both-correct
credit. Directional accuracy was .61644. Median half-exchange was .306
score units and mean absolute half-intercept 1.388.

Within complete matched bundles, 126/169 assigned correctly
[.67683,.80814] but only 46/169 were correct both ways
[.20488,.34331]. This gap was .47337 [.39548,.54900]. There were 167
fully timsTOF pairs and only two outside that group. Equal scan counts
alone retained 201 pairs with .73632/.27861 assignment/both. Among
237 unequal bundles the inferred preference favored the owner with more
scans in 106 cases. The gap persists at equal bundle size and within a
single recorded instrument class. Unobserved protocol, data source,
precursor variations or chemical training frequencies may still matter.
Even a pure candidate term modulated by a query-dependent scale can
survive exchange. The contrast cancels additive terms only.

At ≥.80, 33/47 assigned correctly [.56522,.82840], 14/47 correct both
ways [.15556,.44681]. Only 18 pairs matched completely. Their 16.2
effective components fall below the interval threshold. The primary 438
pairs have 119.0 effective components with the largest holding 5.94%.
Their equal-formula assignment/both were .72017/.27653 and their 318
family-disjoint pairs gave .71069/.27673. For all 40,395 pairs a single
transitive component contains 95.2%, precluding useful cluster intervals.
Equal-formula weighting gave .97722/.90195 and the 3,362 family-disjoint
pairs .98780/.93308. Broad pairs vastly exceeded my forecast. Close
and very close counts fell below my ranges. My .54 both-correct forecast
at ≥.65 was twice the observed .26941.

### 2026-12-11 · Prior inverse models and privileged centering

| Frozen model | All assignment / both | ≥.65 assignment / both | ≥.65 equivalent bundles | ≥.80 assignment / both |
|---|---:|---:|---:|---:|
| 37936 bits | .99205 / .92865 | 311 / 101 | 122 / 32 | 29 / 9 |
| 37936 joint | .99443 / .96519 | 314 / 127 | 126 / 51 | 35 / 14 |
| 38057 catalogue | .99436 / .96121 | 313 / 118 | 126 / 46 | 33 / 14 |
| 38057 contrast | .99379 / .95851 | 304 / 115 | 126 / 41 | 31 / 13 |

The three similarity-restricted columns give counts out of 438, 169
and 47 respectively. At ≥.65, catalogue minus joint was −.00228
[−.04585,.04348] in assignment and −.02055 [−.06763,.02280] in
both correct. Their earlier .02612 full-list RR@25 difference thus
has no resolved counterpart in this measured close-pair experiment.

On the 337 close pairs with other measured owners at this formula,
catalogue's mean other-owner preference agreed with the same winner on
140/233. Subtracting the mean changed both-correct from 91 to 87
(.27003 to .25816), 17 gained and 21 lost. It preserved exchange.
Within the 136 complete matching endpoint pairs with other owners it
changed 39 to 35. When the donor bundles themselves also had to match
the endpoints in recorded library, instrument, adduct, resolution and
polarity, 78 complete endpoint pairs remained, 19 to 23 both-correct
(11 gained, 7 lost). The change in donor conditions also changes the
sample. These small, overlapping subsets cannot isolate instrument
effects. My predicted +.03 primary centering benefit failed. A
correction from averaging other spectra at a known formula is privileged
and gives no evidence of a general solution to the same-winner errors.

### 2026-12-11 · Limits of reciprocal support

Of the 6,343 owners with any ≥.65 catalogue rival, only 617 had a
measured owner tied for closest or uniquely closest, 258 with equivalent
bundles. At ≥.80 the counts were 92/1,032 and 35/1,032. There were 273
mutual nearest pairs at ≥.65 and 45 at ≥.80.

Separately, among 17,592 supported answers there were 10,340 catalogue
first choices strictly above the answer under competition tolerance.
Only 241 had an observed owner for that particular rival. Among the
1,209 first errors at ≥.65 the measured subset was 147, including 72 with
equivalent bundles. At ≥.80 the counts were 155, 18 and 9. These count
directed errors, with the archived physical order resolving equal top
scores. The complete ≥.65 overlap is 0.70% of all strict first errors.
This makes the reciprocal comparison useful for studying a narrow failure
mechanism and weak for estimating total score impact. The assignment
task grants a true alternative and knowledge that the two observations
belong to different candidates. A deployed query has neither guarantee.

38121 passed all six final fixtures in 1.60 s pytest. 38122 took
2.434 process CPU-s, 1.600 GiB peak RSS and .496 GiB anonymous. Compact
signed projections and warm score mappings kept the CPU cost below the
3s estimate. No GPU work. The 121,734-byte report is the sole new
artifact. Both tape and expansion holds from this read are released.

### 2026-12-11 · Retained aggregate

Verified report d87c5a6b and links to 38066 and 38064 before and after
[dense score retirement](2026-12-11_discovery_isomer-grade.md).
The 121,734-byte aggregate and all population digests remain unchanged.
Exact pair-level replay requires regenerated score tapes.
