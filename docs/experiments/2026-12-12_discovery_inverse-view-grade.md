---
date: 2026-12-12
line: discovery
arm: inverse-view-grade
status: completed
result: "40653 exposed products RR@25, anchor vs half +.001586 [−.005620,.008792] on 845 history, −.000575 [−.005806,.004655] on 1,438 prospective. Full anchor subtraction loses .02571/.02828 vs half."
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

40636 passed all five final fixtures in 5.40 pytest seconds and .57 GiB sampled anonymous. Zero omitted power with changed anchor scores is now rejected before any answers open.

### 2026-12-12 · Independent attachment

Signed [40649 issue](../../data/tmp/discovery_inverse_view_20261212/issue.json) 8a2ef5774a71a9023595bc8997fc141206ab23897b78c38c0fe01fa2ce6ce3f1, all 8 policies × 2 exposed roles. Use the previously declared grade budget and contrasts.

### 2026-12-12 · Fixed support and ranking

40653 [grade](../../data/tmp/discovery_inverse_view_grade_20261212/report.json) 316f53cf2140f1b8f4637b77a18e9350eafc979c5dddf11e134d0479234efa5a. The 40486 price and physical support digests, 40482/83 owner, family and truth hashes, and all 40503/04 control scores, cells and conditional losses passed. Maximum change in any composition's log mass 1.14e−13. All 232 and 298 zero-tail rows reproduced half scores exactly under anchor. The historical references represent 581 families and the prospective references 1,438. Include all 845 and 1,438 owners in the corresponding RR means, including 26 empty prospective menus. The historical .85/.15 weights apply to the main RR comparisons. Conditional NLL uses only the 532 and 1,238 reached answers and ordinary owner means. Extra contacts possible. No new model trained.

| Policy | History RR | Prospective RR | History NLL | Prospective NLL |
|---|---:|---:|---:|---:|
| Unchanged | .548382 | .746269 | 1.55732 | .69300 |
| Half | .560202 | .755414 | 1.30560 | .59801 |
| Anchor | .561788 | .754838 | 1.31634 | .59741 |
| Exact | .534490 | .727134 | 1.41020 | .71772 |
| Context | .548107 | .740702 | 1.57256 | .72368 |
| Tail | .547110 | .738913 | 1.52703 | .71595 |
| Shapley | .563647 | .755054 | 1.33037 | .60424 |
| Orthogonal | .563773 | .753781 | 1.30914 | .63188 |

Simultaneous 95% intervals over all 14 announced contrasts per metric and role. The receipt gives every contrast, including the following expected RR@25 changes.

| Contrast | History | Prospective |
|---|---:|---:|
| Anchor − half | +.001586 [−.005620,.008792] | −.000575 [−.005806,.004655] |
| Anchor − unchanged | +.013406 [.000254,.026558] | +.008569 [−.000925,.018063] |
| Exact − unchanged | −.013893 [−.037669,.009884] | −.019135 [−.035619,−.002651] |
| Exact − half | −.025713 [−.045034,−.006392] | −.028280 [−.041557,−.015002] |
| Anchor − context | +.013681 [−.002834,.030197] | +.014137 [.003774,.024499] |
| Anchor − tail | +.014678 [−.001898,.031254] | +.015925 [.005394,.026457] |
| Orthogonal − half | +.003570 [−.002509,.009649] | −.001633 [−.006695,.003429] |

Anchor gained 8 and lost 6 strict firsts against half historically and gained 12 and lost 12 prospectively. Its unweighted within-composition RR change on all owners was +.00109/−.00051. On the upper tail-power quartile the expected +.008 point gain missed in both roles. The historical 212 owners above or at .182456 changed −.00584 [−.02558,.01266], prospective 360 at or above .224578 changed −.00054 [−.00990,.00846]. Those are pointwise paired family intervals. In the three ascending tail-power bins, the changes were +.00177/+.00501/−.00275 historical and −.00109/+.00259/−.00322 prospective. The first historical quartile was empty from the zero ties, as anticipated. For timsTOF changes were +.00294/−.00022. Historical NP250 −.00617 on 99, prospective Enveda NP examples −.00994 on 38. Single scan −.00077/+.00259, multiple scan +.00211/−.00112. Subsets overlap and these raw changes only describe this exposure.

### 2026-12-12 · The sign and the size of the change

The primary conditional NLL change was +.01074 [−.00788,.02936] history, −.00060 [−.01244,.01125] prospective. Both are smaller than forecast. The directional contribution and the step cost were +.00212 + .00862 and −.01117 + .01058 respectively. In the high omitted quartile they were +.01450 + .02896 on the 124 reached historical answers and −.02383 + .02986 on 322 reached prospective. The residual initially improves prospective likelihood, then gives nearly all of it back at the chosen magnitude. That direction also improves on prospective timsTOF (−.01457) but goes the other way on historical timsTOF (+.01316). On the stronger exact subtraction vs half the slope actually favored moving further in both roles (−.12761/−.03694), but the KL penalties .23221/.15665 more than erased it.

The orthogonal projection is a local condition. Slopes ranged from −3.624 to 3.931 and −16.857 to 7.741. The largest absolute changes to half prices were 16.782 and 65.407. KL from half averaged .00867 and .03870 over nonempty menus with peaks .491 and 28.836. One prospective menu therefore accounts for 52.8% of total KL in that arm. For comparison the anchor peaks were .716 and .544, means .01195 and .01151. The projection can assign a large finite price increase to candidates that had negligible local weight.

The observed overlap appears specific to the retained read, with a clearer comparison against context or complementary peaks on prospective. There is no resolved gain over half, and subtracting the entire retained contribution is too aggressive for this frozen representation. The intervention changes input support and normalization. A training experiment that calibrates both nested observations would answer a different question. No public transfer estimate follows.

The two-role grade used 26.94 CPU-s including imports, 22.65 in scope, 3.081 GiB peak RSS, 1.463 GiB sampled anonymous and 4.752 GiB including mapped pages. Keep the 156,094-byte aggregate grade only. No additional score or target files.
