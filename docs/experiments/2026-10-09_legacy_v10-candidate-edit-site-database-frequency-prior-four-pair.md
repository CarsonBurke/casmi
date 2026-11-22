---
date: 2026-10-09
line: legacy
arm: v10-candidate-edit-site-database-frequency-prior-four-pair
status: completed
result: edit/site database-frequency prior rejected: mean paired gain +0.00297 (screen needed +0.008; fit SD .0012); np C3 +.056, pub C3 +.024 but C1/C2 down; in-pool C3 RR .367 -> .415; novel-slot-only control +0.0027
topics: catalogue-prior, c3-absent-truth, ranker-gbdt
moved_from: ABLATIONS.md line 1161 at b2b89c7b
---
### v10 candidate edit/site database-frequency prior: four-pair screen rejected (2026-10-09)

The guided pool already contains 77% of weighted C3 truths, but their conditional RR is about 0.37.
This experiment adds edit identity and radius-1/radius-2 reaction-site evidence to the existing ranker,
estimated from variation recorded in COCONUT/LOTUS. Database membership is a surrogate: neither absence
nor presence establishes biological validity. All eval truth metric keys are excluded as seeds and
products; candidate-local own-route counts are removed, and NP-only evidence is cleared in the
corresponding counterfactual world. Guided and retained NP routes are scored separately.

**Preparation and comparison completed.** mlq 12140 enumerated all 30,000 sampled canonical seeds
in 1,290 s, within its 29-minute cap. The retained corpus contains 464,693 natural-product records after
leave-out. Counts cover 7,039,360 products, including 62,869 recorded products (0.893%), with 38 edit,
160,093 radius-1 and 1,262,234 radius-2 cells. Metric-key checking removed 33 additional truth aliases
missed by canonical-SMILES exclusion. Chemistry/feature checks passed 19 tests in mlq 12146.
Scoring (mlq 12143) completed in 460 s for all 1,371,319 shortlist candidates: 426,422 rows have
NP-route edit/site scores and 694,566 have guided-route scores. The saved score table is reused
by the cached comparison; no enumeration or scoring rerun is scheduled.
Common feature preparation (mlq 12152) took 7.6 s. The sparsity audit finds 791,022 singleton
radius-2 cells out of 1,262,234, and 1,200,718 cells with at most ten products. Most raw site ratios
thus have little support; the prior uses the predeclared hierarchical shrinkage. Applicability counts
are saved separately for true rows and rivals in `score_coverage.csv`, with cell counts in `prior_density.csv`.

The ranking comparison is preregistered as exact matched production stage-2 fits on the full guided
shortlist: cache common features once, then four paired fits with identical forward-score jitter.
The unjittered baseline reuses W1's saved fold models for OOF prediction after comparison with the
immutable deployed source and input provenance; the three jittered baselines are newly fitted.
Saved-model held-out-fold inference (mlq 12153) completed in 7.1 s, checking 141 ordered features,
five 600-round models and seed 0; full re-lifted score parity is additionally required at aggregation.
Each stage was capped at 29 minutes at normal queue priority.
All seven fresh training fits completed in 184.3–213.3 s each (1,372 fit-seconds total).
After the initial timings, remaining fresh fits used a tighter 10-minute cap; aggregation and
reporting are capped at five minutes. Raw predictions, RR arrays and experimental fold models are retained.
Fit predictions are retained. The remaining four pairs were not run because the screen failed.
Before any target ranking results, define that screen as the mean of the four individual paired-fit
gains, each averaged over the frozen historical joint posterior, at least +0.008,
at least three of four positive fixed-composition paired changes, and no statistically clear np/pub
harm. This is a compute-allocation gate, not the +0.013 adoption bar; conflicting evidence needs
inspection before extending the experiment. The bag-of-four gain is reported separately and cannot
replace this screen statistic.
Report the frozen joint composition/obscurity posterior, corrected cleared-score sensitivity,
pool/class changes, query uncertainty and paired fit variation separately. Historical production
OOF training includes np, so np results remain conditional OOF evidence; adoption still requires
the validation protocol above. No submission or production integration has been made.

**Measured decision: reject this arm; no extension, adoption or submission.** Full baseline reconstruction
matched both historical score worlds exactly (maximum absolute error 0). The frozen historical posterior
mean of the four individual paired-fit gains is **+0.002974**, with fit SD 0.001205; all four are positive,
but the predeclared +0.008 compute-extension threshold is missed. Corrected cleared-score calibration
sensitivity gives +0.002854. These posteriors were frozen before the new W1 leaderboard result.
The bag-of-four posterior gain is approximately zero (−0.000005), and is a separate diagnostic.

At fixed composition and obscurity 0.75, mean individual-fit gain is +0.002986, with paired query-bootstrap
SE 0.004023 and 90% interval [−0.003602, +0.009620]. This query uncertainty differs from fit variation
and calibration uncertainty. Original-world cell changes reveal the tradeoff:

| Cell | Mean paired RR change | 90% query-bootstrap interval |
|---|---:|---:|
| np C1 | −0.02690 | [−0.06563, +0.00982] |
| np C2 | −0.01885 | [−0.03771, −0.00054] |
| np C3 | +0.05619 | [+0.02176, +0.09241] |
| pub C1 | −0.01890 | [−0.03429, −0.00540] |
| pub C2 | −0.01680 | [−0.03152, −0.00317] |
| pub C3 | +0.02383 | [+0.01131, +0.03670] |

C3-share stress tests give −0.006286 at share 0.10 and +0.015300 at share 0.55. Among the 544
queries with C3 truth present, weighted conditional RR improves **0.36688 → 0.41480** (+0.04793,
90% interval [+0.02673, +0.06950]); weighted presence remains 0.76965. The 106-query nearest
COCONUT/LOTUS similarity <0.6 subset gains +0.03135, with interval [−0.00417, +0.07121]. This
subset does not satisfy the protocol's nearest-any-database hard-C3 gate. Conditional NP OOF results
are not a new untouched NP selection test. The gains support investigating candidate ranking evidence,
but do not establish this prior as a generally beneficial production change.

**Posthoc novel-slot information control (mlq 12198, 3.1 s wall / 1.7 s pipeline).** From saved predictions only, preserve
every incumbent known-candidate score and the incumbent novel-score slots, then reorder novel identities
using the experimental model. All query score multisets and known-candidate scores match exactly;
RR is unchanged for all 1,408 original-world / 1,396 cleared-world queries where every truth candidate
is known. The 165 / 175 mixed known/novel-truth queries are audited separately and lack that guarantee.
All 2,750 queries, including missing-shortlist zeros and e180, are retained. Independent code review
caught and corrected an inner join that would have omitted e180 before execution.

The control's frozen historical mean individual-fit gain is +0.002715 (fit SD 0.000181), corrected
calibration sensitivity +0.002515, and bag gain +0.002316. Fixed-composition mean gain is +0.002754,
90% paired query interval [−0.000240, +0.005899]. C3 in-pool RR improves only 0.36688 → 0.37904
(+0.01217, interval [−0.00117, +0.02537]), versus +0.04793 for unrestricted experimental predictions.
Most of the original C3 gain disappears under incumbent-slot constraints, suggesting that group-score
changes matter. The constraint can also reintroduce incumbent score ties, so it does not isolate a sole
causal mechanism. Preserved-slot reordering retains a small signal without establishing an adoption-worthy gain. This exploratory control
used no additional fitting or leaderboard conditioning, does not reopen the rejected original arm,
and cannot substitute for independent adoption validation. No further training pairs are warranted.
Saved report: `data/tmp/v10_edit/controls/novel_slots_report.json`.

Artifacts: `data/tmp/v10_edit/prior/`, runtime source/input manifests, `summary_bag4.json`, paired RR arrays,
and build log in `data/tmp/v10_edit/`; `target_report_bag4.json` and frozen calibration reconstruction
in `data/tmp/v10_handoff/calibration/`. Aggregate and reports completed within their five-minute caps.

