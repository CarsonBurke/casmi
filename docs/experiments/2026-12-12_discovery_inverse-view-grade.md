---
date: 2026-12-12
line: discovery
arm: inverse-view-grade
status: planned
result: unknown
---

## 2026-12-12: inverse-view-grade (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-12-12 · Which part of the native preference should survive?

Implementation in [inverse_view_grade.py](../../scripts/discovery/inverse_view_grade.py) and [fixtures](../../tests/test_discovery_inverse_view_grade.py), aggregate receipts at [inverse_view_grade](../../data/tmp/discovery_inverse_view_grade_20261212/).

Records searches for inverse-view-grade and inverse-conditional-view found the [conditional observation proposal](../ideas/inverse-conditional-view.md). Searches for 40482 and 40503 found the [balanced products physical grade](2026-12-12_discovery_deployment-regate-reader.md) and [unchanged and half native releases](2026-12-12_discovery_prospective-regate.md). Half native increased expected RR through rank 25 by .01182 historical and .00914 prospective but both timsTOF subsets slipped. A physical likelihood and an inverse can both read ions explainable by the physical model. Does subtracting the native contribution predicted from those observations preserve complementary evidence better than a scalar attenuation?

Grade only the existing exposed 845 historical owners (.85 members, .15 masked) and 1,438 prospective owners (unweighted). Use 40125 balanced products with the 40205 like reader and signed D, identical 128 slots per owner, fixed log mass per owner and composition, one representative per metric key, expected tie credit, every miss or empty menu worth zero. Independent grade only after all new controls and scores are sealed. Check raw fields and unchanged and half prices against the signed 40486 hashes. Then restore the canonical issue judge and check owners, family and truth hashes against 40482/83. Reproduce 40503/04 historical .54838/.56020 and prospective .74627/.75541 and reached conditional losses. No changes to search, fit, admission or source data. Exposed production descendants can have additional contacts. No protected, test, promotion or predictive evaluation claims.

Primary comparison is physical-anchor subtraction against half, with unchanged native as the reference for absolute movement. Secondary controls and their exact names will be bound before grade. Use 8,192 paired family draws and simultaneous 95% intervals within each role and metric. Measure expected RR through rank 25 on everyone, conditional structure NLL on all reached answers, plus descriptive movement of firsts, within-composition rank and acquisition cells, including timsTOF and single/multi scan. Split by energy outside the anchor read, checking whether improvement concentrates where complementary evidence is available. Predeclare equal-frequency thirds of this observable within role using one-third and two-thirds quantiles without splitting ties. Singletons should preserve conditional probabilities exactly. The original inverse was trained on intact spectra and the altered acquisition is a shift. Forecast anchor minus half −.004 historical and −.003 prospective with −.001 / −.001 on timsTOF, and anchor minus unchanged +.008 / +.006 overall. Predict higher NLL than half by .04 / .02 nats on reached answers. A sensitivity assay of already learned features cannot decide the ceiling of a conditional refit.

CPU only. Tiny synthetic custody, metric and contrast fixtures through cpujob with 1 CPU 3 GiB 32s, .002 CPU-h, .9 GiB RSS, .5 GiB anonymous, floor 2s imports and <.1s fixtures. One grade reads the signed two-role release once and restores the prior judge sequentially. 2 CPUs 5 GiB 79s, .012 CPU-h, 3.6 GiB RSS and 1.9 GiB anonymous. Floor ~9 CPU-s authenticating measured menus once and ~10 CPU-s per role attaching the exact exposed labels plus a shared family bootstrap, versus 25.4/23.1 CPU-s including repeated source reads in 40503/04. Store aggregate grades only.

### 2026-12-12 · Fixed contrast family and directional evidence

Use all eight issued prices. The six trials are anchor, exact, context, tail, shapley and orthogonal. Compare each to half and unchanged, plus anchor vs context and anchor vs tail to measure whether physically supported evidence behaves differently from a placebo. Fourteen contrasts per role and metric, anchor minus half primary, exact minus unchanged secondary. Use the signed per-owner tail_power statistic for thirds. Report the number of owners, reached answers and descriptive conditional losses within these strata and original acquisition cells.

Separate directional misalignment from taking a step that is too large. In each retained answer composition, let d be the new minus reference price, p the conditional probabilities under the reference and q those under the trial. Then conditional NLL change equals E_p[d] − d_truth + KL(p || q) exactly. The first term is the local slope for an infinitesimal move. The second is the positive cost of a full step. Require this identity for every retained answer. Predict the slope against half will be weakly negative for anchor on average but positive on timsTOF, while the larger KL term erases the average gain. These decompositions are diagnostics without any refit or choice of step on these outcomes.

### 2026-12-12 · Explicit upper-quartile hypothesis

The proposer forecasts +.008 RR through rank 25 for anchor vs half in the upper quartile of tail_power on each role. Compute quartiles within each complete role, assigning tied observations at boundaries together to the higher bin. Include both the thirds and quartiles as descriptive strata and a separate paired family interval for the fixed upper-quartile hypothesis. Subgroup means are unweighted. This is a conditional read on the exposed population.

### 2026-12-12 · Fixture and numerical checks

40596 passed four synthetic fixtures including repeated group identifiers across owners, noncontiguous positions, an empty row, padding, expected tie credit, control tampering, composition movement and the exact slope-plus-KL decomposition. 5.71 pytest seconds, .58 GiB sampled anonymous. Report maximum absolute Fisher slope and finite price displacement from half. The weighted projection can extrapolate at nearly empty positions when the modal native variance is tiny. Add a synthetic complete grade fixture and rerun for the same fixture budget.

40617 passed all five fixtures in 4.64 pytest seconds, .63 GiB sampled anonymous, including the entire 14-contrast grade and family bootstrap on artificial menus. For the requested Fisher sanity check extend the answer-free price verification to report the full signed slope range and KL from half across every nonempty menu. Compare the complete-menu read against the already registered reached-answer decomposition. Expect the largest forward KL to exceed its mean by a factor of ten. Same CPU fixture budget.

40623 passed all five fixtures in 5.60 pytest seconds and .55 GiB sampled anonymous, including direct KL on sparse repeated compositions and complete menus. [40615](2026-12-12_discovery_inverse-conditional-view.md) reports exhaustive retention for 232/845 historical rows, so the lower quartile can be empty. Keep the declared tie rule and report the zero tail-power stratum separately. Require anchor and half to be bitwise equal there. Same CPU fixture budget.
