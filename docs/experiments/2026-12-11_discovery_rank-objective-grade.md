---
date: 2026-12-11
line: discovery
arm: rank-objective-grade
status: running
result: unknown
topics: writer, neural-ranker, forward-model, eval-protocol, metric-key
code: scripts/discovery/rank_objective_grade.py
scratch: data/tmp/discovery_rank_objective_grade_20261211
---

## 2026-12-11 · Independent grade of ranking objectives on fixed v8 evidence

### Before grading

Records search found [37958](2026-12-11_discovery_common-choice-grade.md) at .786987 for conditional versus .785819 for Direct + N and .781177 for Direct on 839 held-library development owners. Conditional promoted two of 31 exclusive answers. [37849](2026-12-11_discovery_rival-ceiling.md) used labels to measure potential from conditional selection, [37838](2026-12-11_discovery_rival-field.md) showed a gap between ordinary folds and held libraries. No earlier rank-objective record appeared. The question is how much of the remaining ranking gap can be closed by a different fitting target and measured competitor features. The lead owns the ranker design, objective specification and idea. This judge independently checks the controls and the accounting.

**Fixed grade.** Only the refit 839 roster from 37958 after excluding all six owners in three V5-contact families. All 52 misses stay in. Preserve all issued positions, retained unsupported answers and fallbacks. Recover the signed observations and numerical inputs with the frozen 37958 reader. Pass only v8 to the ranker. Freeze design before ledger attachment. Rebuild Direct and Direct + N from their matching archived fits. Refit the identical conditional baseline. Require all three order digests and every shared cell, and compare conditional parameters to 37958. Remove the entire receiving family across library boundaries on every fold. Profiles, coefficients and labels from receiving owners do not enter training. All observations are exposed development. No fresh offer generation, protected set, submission or policy selection.

**Primary comparison.** Whole-library full minus conditional on expected RR@25 in the .85 members and .15 masked mix. Ordinary panel folds are secondary. For each split compare retained, rr, context, ions, full, full_rr, without_origin and neutral_e against conditional. Also compare rr−retained, full_rr−full, full−context, full−ions, full−without_origin and full−neutral_e. No cross-split pairs or added control contrasts. Use the 37958 bootstrap, 8,192 paired draws over 578 merged families conditioning on the fitted outputs, simultaneous 95% over the 28 exact comparisons and pointwise for cells with at least 20 families. Keep utility scores for ranking only, with no probability comparison.

**Accounting.** Decompose unit credit in each cell and exact into unattainable answers, retained outside first 25, rank loss within paid slots and measured credit. Account for ties crossing the cutoff. Measure gross gains and costs separately, with net compared against the paired grade. Also report expected and literal firsts, paid counts, writer-exclusive and shared NP results and contribution to the exact changes by the four disjoint 37958 groups. The truth-available ceiling is a diagnostic and never enters fitting. The prior 569/604 and 218/235 retained counts imply an exact ceiling of .939894, .152907 above conditional. A loss between this ceiling and a ranker can include intrinsically ambiguous competitors and unmeasured acquisition effects.

**Predictions.** I expect full .789 exact, .636 masked and 3/31 exclusive firsts on held libraries. Subjective 60% that full beats conditional, 45% that full_rr beats full. A utility surrogate can sharpen a very close contest but give little useful slope to the long tail. Expect keeping all competitors while removing the outside event alone to change exact by less than .003. These are judgments before reading any new model outcome.

**Compute.** Synthetic tests via CPUjob 1 CPU, 2G, 29s, .8–5 CPU-s / .45 GiB RSS against .6 CPU-s / .20 GiB import and NumPy fixture floor. One integration fixture after model freeze under the same budget. Estimate one grade at 7–29 CPU-s (.0081 CPU-h), 1.2 GiB RSS, .9 GiB anonymous, floor about 4 CPU-s and .75 GiB for the immutable reconstruction, 13 fold fits and bootstrap from 37958. CPUjob 2 CPUs 3G 59s with one BLAS thread. Revisit this before launch against actual ion reader and utility costs. No GPU. Require explicit GO on the exact model and ion digests before the single grade. Keep only its aggregate receipt.

### 2026-12-11 · Scope expansion before any model run or custody test

The [lead design](2026-12-11_discovery_rank-objective.md) adds full_retained to hold observation support constant for the larger model, unranked and unpriced to separate the inherited order from source effects. Add these three against conditional and include full_rr−full_retained, full−unranked, full−unpriced. This fixes 20 contrasts per axis, 40 simultaneous exact contrasts total. Predictions before seeing outcomes are |full_retained−full| <.003 and unranked worse than unpriced in the .85/.15 objective. The same 37958 physical preimage includes v10_48 only for hash verification. Only the v8 member enters the ranker. Bind the [37962 native neutral intervention](2026-12-11_discovery_common-e-channel.md) and [37918 ion arrays](2026-12-11_discovery_rival-ions.md) separately. Measured ion summaries include native E in their opponent weights. Holding them fixed while feeding neutral E elsewhere isolates the latter paths only. The numerical design remains frozen before any outcome ledger.

Integration fixture now includes a Numba kernel. CPUjob one CPU 3G 46s, predicted 3–12 CPU-s / 1.15 GiB RSS against roughly 2 CPU-s / .65 GiB imports, compilation and one 620-owner fit. Test via the real training function using only a deterministic synthetic menu with synthetic neutral and ion coordinates. No physical data reads. Real read to be recosted after the fixture.

### 2026-12-11 · Custody and integration before GO

[Judge](../../scripts/discovery/rank_objective_grade.py) aae1fe78. 37980 passed [five synthetic tests](../../tests/test_discovery_rank_objective_grade.py), .849 CPU-s and .301 GiB process RSS. They cover exclusive exposure of v8 to the model, the 20-pair registry and two axes, family removal in fitting, a tie spanning ranks 25 and 26, unavailable answers, gross versus net arithmetic with a nonrepresentative group mix, utility diagnostics, and changes to the prior controls.

37984 passed the [production-width integration fixture](../../tests/test_discovery_rank_objective_grade_integration.py) at model 3e0e3497, 4.25 CPU-s and 1.018 GiB peak process RSS. Synthetic ion columns and a synthetic neutral score replaced both readers. Numerical prices and diagnostics for conditional were bitwise equal to the 37958 control. One 720-owner design took 1.00s and 620-owner 12-arm fit .701s. No development tape was opened.

Revised estimate 13–31 CPU-s (.0086 CPU-h) and 1.8 GiB RSS, 1.15 GiB anonymous. Estimated floor about 9 CPU-s and 1.1 GiB given 13 sets of utility fits, immutable reconstruction, measured ion contrasts and paired grade. CPUjob 3G / 2 CPUs / 59s, single-thread BLAS. Zero GPU. No secondary roster or adaptive comparisons.
