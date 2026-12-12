---
date: 2026-12-12
line: discovery
arm: recurrence-contrast
status: running
result: unknown
topics: inverse, architecture, training-recipe, dev-panels
code: src/casmi/inverse/recurrence_contrast.py, scripts/discovery/recurrence_contrast_fit.py
scratch: data/tmp/discovery_recurrence_contrast_20261212/
---

## 2026-12-12 · Where did the weak fragment land?

Records searches for recurrent ions, recurrent events, omitted-ion, shifted null, shifted nuisance, conditional randomization and three windows found [39821](2026-12-12_discovery_observed-tail-inventory.md), [39916](2026-12-12_discovery_observed-tail-contrast.md), [40072/73](2026-12-12_discovery_prospective-probes.md) and [40162/70](2026-12-12_discovery_recurrence-routes.md). No prior trial of conditional location on these three windows. On the 1,438 there were 71,451 eligible components vs 52,074.5 in displacement controls. Almost all excess was in components supporting multiple molecules. A fixed central reward did little to change correct decisions. An omitted repeated peak that matches no retained ion was also inaccessible to [39963](2026-12-12_discovery_scan-marks.md). Its controls show that query-wide calibration contributes substantially. A reciprocal correction should keep common measurement properties fixed.

[Recurrence contrast](../ideas/recurrence-contrast.md). For each recurrent cluster that has no retained anchor, compare the actual position with two controls displaced by ±11.2334 mDa. Within each window, integrate the likelihood ratio M over the directed K1/K2 path assignments, summed before log scoring. Score log(1+M0)−log(1+(M0+Mplus+Mminus)/3), the log likelihood ratio of the observed versus exchangeable location under a unit background. Positive contribution is bounded by log(3), and exactly zero when all locations have equal evidence including all absent. This approximates a local background. Displacements may still change chemistry in a directional way. Never show phase to the predictor. Divide the summed cluster scores by square root of scan count. Use exact multi-owner geometry and virtual positions, no label-dependent candidate projection.

Train four readers on the same [39845](2026-12-12_discovery_cross-formula.md) 70,902 FIT, four passes, all admitted cross-formula competitors, preserving the 39963 quality head. Direct learns an event intensity from acquisition and signed chemistry residual descriptors, only charging log(1+M0). Centered uses those same features with the three-way normalization. Chemical adds projection of the actual directed site states, shared by both the retained likelihood and omitted components. Conditional also exposes the number of supporting drawings across the local formula and full menu. Compare direct, centered, chemical, conditional to the identical 39963 quality and 39862 cross. Controls on conditional erase the evidence channel or substitute either displaced location as the measured one. Q is the unit of resampling. Primary contrast conditional vs quality on 1,438 and 845 existing exposed raw products only. Source geometry provides no other releases. Grade all misses, conditional NLL, paired simultaneous RR, true isomers and dense vs sparse opportunities. Protect all other roles.

Prediction .731/.513 for conditional vs quality .722864/.506241. I expect direct .724/.503, centered .727/.508 and chemical .730/.512. Reversal costs .012 or more prospective, left/right differ by <.003. Most likely failure modes are high covariance with the strong 96-ion decision, acquisition density cues masquerading as chemistry and a nonexchangeable displaced reference. This is a test of incremental information with a fixed axis of close rivals, not an absolute estimate for a new submission.

CPU fixtures and plan .008 CPU-h vs .002, 1GiB vs .5. Expect B128 FIT plus adapter to hold 20–24GiB device vs 15.6 base and ~4.3 payload. At ~462k events per batch and GPU resident lookups, 5–7.5ms/step vs 4.6ms base. Profile four ×96 warm 19–28s incl load, floor 14s, 3GiB host vs 1.8 anonymous plus ~1GiB mapped. Full four fits 65–92 GPU-s vs ~56. Production-free two-role raw issuance ~18s vs 9s, 4GiB host vs 2.2, 6GiB device. CPU grades .015 CPU-h vs .005, 3GiB vs .9. Refine after adapter and profile.

### 2026-12-12 · Real path profile

40306 twelve tests passed, .57 GiB anon. 40342 independent adapter field and exact schedule check. 40351 plan. 40355 real FIT profile 14.28s, 1.81 GiB anon and 2.86 RSS, allocated 20.29 and reserved 21.85 GiB. 48 warm steps .208/.209/.231/.232s. Complete 2,216 steps per arm predict 40.6 GPU-s of actual replay plus ~14s loading and startup. Below the original estimate. 4G host, 24 GiB device, 88s wall guard including observed I/O variance.
