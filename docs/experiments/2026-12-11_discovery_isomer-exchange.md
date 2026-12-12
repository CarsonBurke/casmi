---
date: 2026-12-11
line: discovery
arm: isomer-exchange
status: running
result: unknown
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
