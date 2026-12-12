---
date: 2026-12-12
line: discovery
arm: analog-anchors
status: running
result: unknown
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
