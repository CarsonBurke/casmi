---
date: 2026-12-12
line: discovery
arm: analog-anchors
status: completed
result: "39074 supplied-formula 18,038. Candidate power .616415 plus analog inventory .623109 (+.006694 simultaneous [.004926,.008461]). Reliability .634235 plus localized transfer .640438 (+.006202 [.004121,.008284])."
topics: analogs, library-matching, inverse, architecture
code: scripts/discovery/analog_memory_anchors.py
scratch: data/tmp/discovery_analog_anchors_20261212/
---

## 2026-12-12 · Which part of the paired-ion gain needs an actual analog?

Search for analog-memory and ion-bridge found [38841](2026-12-12_discovery_analog-memory.md), [147M incidences](2026-12-12_discovery_ion-bridge.md), [the cleavage feature design](2026-12-12_discovery_cleavage-features.md) and [the complementary cleavage diagnostic](2026-12-12_discovery_cleavage-grade.md). Under OOF count arithmetic, measured reference peak incidence alone gave .609596 and inventory agreement .616100. The candidate's bridge assignment itself may carry most of this support. Measure the candidate alone with all observed fragment power, once per measured tuple, independently of shared analogs. Add separately a residual-dependent power and an ambiguity-adjusted power. Compare to the signed 38841 counterparts using the same bins, smoothing, training complement and issued supports.

Forecast .600–.625 RR from the candidate-only support under the count ratio and .25–.38 alone. Predict candidate power may dominate simple shared paired-peak incidence. If paired reference inventory contributes genuinely new information, a joint count table should gain at least .002 over candidate power, with a no-donor control under identical bins. A shift in composition, carrier or source may change the outcome. The 18,038 owner panel is already development and this follow-up is adaptive. Seal every read before contact. No deployment claim.

Admission. Use [the shared bridge inputs](2026-12-12_discovery_ion-bridge.md). Profile one 1024-owner even slice of receiver. Four CPUs 4 GiB 50 s, expected .004 CPU-h, 2.1 GiB RSS, floor .0012 CPU-h and .8 GiB shared views plus one pass per assigned event. CPU only. No model fit. Unit checks one CPU 3 GiB 42 s, .003 CPU-h, .8 GiB RSS vs .0006 CPU-h and .4 GiB minimum imports.

### 2026-12-12 · Control kernel

38961 passed three fixtures w.r.t. repeated orientations, common-peaks, shared fractional drift and empty scans. 38972 profiled 1024 uniformly spaced menus. Opening the signed source took 2.16 s, computation 3.06 s including compilation, .00791 s warm, 115,952 slots with eligible product power. Total 6.75 CPU-s and 1.20 GiB RSS, .58 GiB anonymous. Every fragment at least 1.6 Da below its measured parent is eligible. A measured tuple has one weight regardless of the number of possible origins. Controls give each tuple its selected fraction, one vote, square root of the fraction, that square root times the maximum calibration reliability, or the latter downweighted by the square root of candidate assignment ambiguity. Reliability uses the same 1 mDa plus 5 ppm quadratic scale and shared parent-product drift as [38802](2026-12-12_discovery_cleavage-features.md). The specificity control multiplies square-root intensity by log((1 + candidates)/(1 + candidates with a witness)), then weights by reliability. Eligibility requires at least one candidate with an assignment. These controls receive no donor signals.

Issue full FIT and receiver signed channels. Forecast warm native lower bound .55 and .14 s wall plus 8.49 and 3.49 CPU-s signed role verification, .44/.11 GB ion observations and .22/.055 GB outputs. Budget 4 CPUs 6 GiB 54 s FIT and 4 CPUs 4 GiB 37 s receiver, predict .005/.002 CPU-h, 3.2/1.7 GiB RSS, 1.5/.9 GiB anonymous. Retain the channels to enable the same paired residual diagnostic with any fixed score tape without opening labels. No GPU.

38975 assigned 8,061,093 FIT positions eligible power. 10.19 CPU-s, 2.65 GiB RSS, 1.24 GiB anonymous. 38976 assigned 2,045,038 receiver positions eligible power. 3.82 CPU-s, 1.34 GiB RSS, .58 GiB anonymous. Both panels retain all decisions, including candidates with no assigned power.

Compare [38841's locked counts](../../data/tmp/discovery_analog_memory_20261212/balance/receipt.json) to the candidate-only controls, reusing the pricing bins and that tape's SHA-checked receiver support. Include a two-dimensional count ratio of each of power and calibrated reliability with each of shared incidence, inventory, drawing vote, localized union, displaced vote and candidate specificity. Primary comparison is power+inventory vs power, with displaced control. Secondary examine signed residual feature mass at the actual correct position minus expected under the [38849](2026-12-12_discovery_cleavage-grade.md) posterior. A positive mean is a held conditional log-likelihood derivative for a linear increment. An intercept or overconfidence can change it. Do not reprice the stronger read or estimate a threshold. Exact all-family comparisons via the 4096 resamples of [38841](2026-12-12_discovery_analog-memory.md). Expected calibrated support .61–.65, power+inventory at least .002 above power and no adequate incremental evidence from a displaced vote.

Use the 38837 profile as a lower bound. Counting ~15 signal coordinates and 18 ledgers under 2 CPUs 4 GiB 44s, .003 CPU-h forecast and 2.5 GiB RSS, .9 GiB anonymous (floor .001 CPU-h, .55 GiB framework, .23 GiB prices and 1.4 GB input hashing). Grade separately after sealing via 2 CPUs 5 GiB 54s, .004 CPU-h forecast and 2.4 GiB RSS, 1.5 GiB anonymous vs .001 CPU-h and .9 GiB hashing and marks.

### 2026-12-12 · Sealed conditional controls

39051 [froze](../../data/tmp/discovery_analog_anchors_20261212/frozen.json) 35 price vectors with SHA 6c05072f, 8.86 CPU-s, 2.03 GiB RSS, 1.09 GiB anonymous. 39074 recomputed them exactly and opened [grades](../../data/tmp/discovery_analog_anchors_20261212/grade.json) cd957b44. 7.46 CPU-s, 1.86 GiB RSS and 1.12 GiB anonymous. No GPU use. Every supplied-formula receiver owner counted, including 446 absent from the catalogue and 742 others absent from the first 128. Family resampling uses [the 38841 protocol](2026-12-12_discovery_analog-memory.md) with joint 95% intervals within the predeclared contrast family. All outcomes are adaptive development reads.

Candidate power alone .293182 RR@25 and calibrated against unmodified Structure .616415 versus .576972. The latter is tied with analog inventory .616100 (+.000315 [−.002441,.003072]) and exceeds shared peak incidence .609596 (+.006819 [.004538,.009099]). Reliable candidate incidence scores .369993 alone and .634235 calibrated. Specificity .350556 alone and .636660 calibrated. The effect of the second channel in the two-dimensional count table depends on the first.

| Added evidence | ΔRR over candidate power | ΔRR over reliability |
|---|---|---|
| Shared peaks | .001500 [.000437,.002562] | .001279 [.000143,.002416] |
| Same inventory | .006694 [.004926,.008461] | .002356 [.001063,.003650] |
| Drawing vote | .007709 [.005420,.009999] | .003866 [.001772,.005960] |
| Localized rooted union | .010782 [.008300,.013264] | .006202 [.004121,.008284] |
| Displaced vote | −.000038 [−.001386,.001309] | −.000473 [−.001856,.000909] |
| Candidate specificity | .020338 [.017539,.023138] | .003810 [.002173,.005448] |

The primary inventory gain clears the .002 forecast. The larger base-rate gains mostly track candidate-only reliability. The localized union retains information under both controls. A single aggregate localization vote still includes Tanimoto and match power. Isolating atom identity would require a matched control with identical inputs except the rooted identity condition.

On the 16,850 reached owners, the [38849](2026-12-12_discovery_cleavage-grade.md) paired and paired_joint prices have localized log-likelihood slopes +.005960 [.004649,.007271] and +.005049 [.003779,.006319]. Under paired_joint, drawing vote +.000760 [.000160,.001359], shared peaks −.000859 [−.001911,.000193], inventory +.000039 [−.000987,.001066], calibrated candidate power −.000769 [−.001494,−.000044], and displaced vote −.000058 [−.000222,.000106]. Each baseline has its own simultaneous family. Feature scales differ. Signs here indicate infinitesimal softmax gradients on this conditional menu, without any measured movement of ranks. The positive localized derivative is consistent with [38973's learned increment](2026-12-12_discovery_context-reader.md). Do not promote these tables to a served scorer or infer public score from their gains.

### 2026-12-12 · Implementation clarification

The phrase "includes Tanimoto" above is inaccurate. [The local accumulator](../../src/casmi/inverse/analog_memory_local.py) uses spectral pair weights and unique rooted assignments only. Tanimoto enters the separate drawing vote. Molecular similarity can correlate with the localized union, since preserving larger rooted regions typically preserves local neighborhoods.
