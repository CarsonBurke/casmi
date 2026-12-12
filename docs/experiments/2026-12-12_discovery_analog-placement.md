---
date: 2026-12-12
line: discovery
arm: analog-placement
status: completed
result: "39244 supplied-formula TRAIN. Literal hit 35/18,038. 34 competitive same-parent cases, pair .76646 vs direct .43245 (+.33401 simultaneous [.18336,.48465]), RR .5303 vs ties .3652. 40% ties."
topics: analogs, generation, inverse, library-matching, dev-panels
code: scripts/discovery/analog_memory_placement.py
scratch: data/tmp/discovery_analog_raw_20261212/placement/
---

## 2026-12-12 · Is the edited position determined conditional on parent and formula displacement?

Records search 39166, novel-witness, site-diff, single edit, nested-fragment, in-context-library. [39166](2026-12-12_discovery_rel-raw-hazard.md) places few historical edits first when the catalogue competes. [39128](2026-12-12_discovery_novel-witness.md) finds one local parent for 97/97 masked NP. [Site-diff](2026-11-26_codex-modifinder-align_site-diff.md) won 12/18 positional comparisons, too few to establish transfer across chemistry. [39074](2026-12-12_discovery_analog-anchors.md) retained positive localized support after conditioning on the physical reader. [39169](2026-12-12_discovery_analog-sites.md) delivered the measured-parent route to the writer. Determine whether the edit position itself is recoverable.

On the supplied-composition TRAIN 18,038 development panel only, use the exact [signed FIT alignment](2026-12-12_discovery_analog-memory.md) from disjoint families, unchanged top eight. Condition on each measured donor independently. Enumerate all exact rules with the right elemental displacement using the raw signed donor drawing and [local_transduction](../../src/casmi/inverse/local_transduction.py), using a single certificate calculation per donor and rule. Freeze site scores, move handles and product digests before consulting this judge. Grade strict literal certificates ignoring stereo. Exact digest hits are rechecked against the full graph certificate. Tautomer variants can count as missed. No supplied answer may nominate a parent. A move has not passed the sanitized export test here. Unknown physical validity of negatives may make separation optimistic.

Primary conditional read. Each parent and displacement with a reached literal answer and ≥2 distinct product drawings is one comparison set. A symmetric duplicate has the mean of the tied site's evidence. Average parents per owner first. Measure pairwise accuracy over all distinct alternatives with ties .5, tie-aware RR@25 and first. Primary [39169](2026-12-12_discovery_analog-sites.md) mean endpoint support against uniform ties. Use the removed vertex for dropout or contraction, the added port or substituted vertex for terminal addition or exchange, both endpoints for bond changes. Same-rule-only secondary arm. Controls preserve the peak pairs and force all retained orientations direct, or invert the proposed orientation. Further compare a joint endpoint score requiring both endpoints on the same affected side, plus a robust probability pooling score with 10% background per measured pair. With enough incumbent opportunities, compare Structure and the paired joint reader among the same generated drawings offered in the first 128, verified by physical graph digest. Report every denominator. Family-clustered joint intervals within each contrast family. This is an adaptive diagnosis. No automatic promotion.

Predict .03–.13 of owners have a single-edit literal witness, .57–.70 primary pair accuracy, ≥.02 above forced direct, tie fraction .2–.5. Conditional on same-rule expect more ties and .54–.65. A forced-direct tie would weaken the claim that observed shifts are essential. Low reach or occupancy would identify an upstream donor-support issue. No inference on leaderboard.

Admission CPU only. First profile a uniform owner slice of 1,024 through the actual projection, physical rule screen and product enumeration, warm repeats on query-dependent evidence only. 3 CPUs 5 GiB 68s, .006 CPU-h, 2.4 GiB RSS, 1.7 GiB anonymous vs .0015 CPU-h and .8 GiB framework + 70902×96×16×4 + supplied views minimum. Include enumeration cost separately. Checks one CPU 3 GiB 36 s, .002 CPU-h and .7 GiB RSS, vs .0005 CPU-h and .4 GiB minimum.

39217 passed two checks, including cross-assignment conflict on a bond edit. 39228 profiled 1,024 owners with 477 parent pairs. 334 have a composition match, 297 generated offers, 260 multiple moves before symmetry removal. 6,197 offers, zero certificate refusal. 366 pairs have both shift and direct oriented branch witnesses. .711s signed projection, .699s parent reads and enumeration including .312s first graph, 1.864s measured pooling and .00092s warm. Exact agreement with 39169 endpoint averages to 1e-6. 8.15 CPU-s, 1.77 GiB RSS and 1.25 GiB anonymous. Prefix d24862d4 retained for reusing all 477 draws.

Full issuance estimates 109k moves, 8.4k distinct parents before repeated-pair sharing. Floor .71s projection, 6.8s unique graphs and .016s warm pricing plus framework. 3 CPUs 5 GiB 49 s, .004 CPU-h and 2.3 GiB RSS, 1.5 GiB anonymous forecast versus .002 CPU-h and .85 GiB minimal resident. No GPU.

39232 [froze](../../data/tmp/discovery_analog_raw_20261212/placement/proposals/receipt.json) cf19f4a2 before any placement outcome. 9,007 query-parent pairs across 6,026 owners, 8,638 unique parent displacements, including all 477 reuses. 109,702 generated moves with zero refused certificates, 114,533 handles offered to owners, 5,423 with offers and 4,847 with multiple moves before symmetry. 6,744 pairs have both directional observations. 1.41s verification, 1.30s fresh enumeration, .0325s alignment, 7.11 CPU-s, 2.02 GiB RSS and 1.26 GiB anonymous. Better than the cold profile implied given amortized graph access.

Open the signed TRAIN fold-0 labels only via the verified menu, after confirming the proposal receipt and both incumbent scores. Compare strict literal certs against cached targets with rechecks on matches. Judge all, same-rule and both-orientation subsets, plus incumbent-matched physical graphs where the answer and at least one other edit are visible. Use 4,096 family resamples for each of these predeclared subsets. Forecast .006 CPU-h 2.8 GiB RSS, 1.6 GiB anonymous versus .0015 CPU-h and .8 GiB imports + minimum signed inputs, candidate matches and graph checks. Three CPU 5 GiB 65 s. No GPU.

### 2026-12-12 · Site separation with fixed parent and displacement

39244 [opened](../../data/tmp/discovery_analog_raw_20261212/placement/grade.json) 2317c181 after cf19f4a2. 8.25 CPU-s, 1.35 GiB RSS and .80 GiB anonymous. Strict literal reach 35/18,038 (.00194), below forecast. Two outside the catalogue, none represented below rank 128, three others outside the first 25. No second source. One reached parent offered a single distinct drawing. Among 34 contests from 32 families, mean 16.8 choices. Individual family resampling uses joint 95% bands across contrasts per metric and cohort.

| Condition | Owners | Measured pair | Forced direct | Δ vs direct | Measured RR | Tie-only RR | Tie fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent and displacement fixed | 34 | .76646 | .43245 | .33401 [.18336,.48465] | .5303 | .3652 | .4001 |
| Direct and shifted evidence | 28 | .77021 | .40418 | .36604 [.19641,.53567] | .5239 | .3577 | .3782 |
| Exact rule fixed | 34 | .78446 | .43001 | .35445 [.18415,.52474] | .5927 | .3936 | .4311 |
| Multiple drawings in prior 128 | 8 | .54688 | .67188 | −.1250 [−.42857,.17857] | .6927 | .6560 | .6562 |

Pair accuracy lift against ties .26646 [.19895,.33396] and RR lift .16510 [.10676,.22344] exceed prior expectation on this conditional subset. Joint endpoints change pair accuracy −.00650 [−.01640,.00340] relative to averaging them. Matching incumbent contests are too few to justify overriding the trained reader (pair .70833 Structure and .87500 paired_joint). The 34 same-rule witnesses were 11 replacements, 11 ring openings, six closures, three contractions, one each insertion, addition and removal. No simple redox. [Family withholding](../../scripts/discovery/panel_inner_folds.py) joins scaffolds, skeletons and Morgan neighbors transitively with measured copies. Many exact donor relationships are ineligible regardless of retrieval. This experiment estimates the position mechanism on witnessed changes and leaves support in real unknown families open.
