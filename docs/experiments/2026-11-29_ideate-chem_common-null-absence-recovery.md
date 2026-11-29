---
date: 2026-11-29
line: ideate-chem
arm: common-null-absence-recovery
status: planned
result: unknown
---

## 2026-11-29: common-null-absence-recovery (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Predictions and gate before opening any recovery outcomes

Test whether the absence mixture can recover candidate miss rate
without interpreting reader degradation as prevalence. The prior
Stage-2 label-shift experiment confounded instrument and candidate
coverage. The exchangeable-reference experiment duplicated the
uniform prior with the absent branch. Neither comparison tested
independent changes to both causes.

Use signed NP500 fixed-right candidate slates with stock
Forward-v4.0 and Physics-v5 on right spectra and truly foreign
raw donors, matched by query, key and drawing ordinal. Select
naturally reached cases with enough exact draws for 32 slots.
Hold 31 hashed distinct decoys fixed and exchange the naturally
offered truth for a reserved decoy in the synthetic absent role.
The treatment therefore cannot signal absence through width.
Do not label condition or backfill any actual issued list.
The estimand is shortlist absence under controlled deletion.
Retain genuinely absent natural cases as an external calibration
stress where the untouched archive has enough candidates.

Calibrate two predeclared statistics, maximum standardized
reader consensus and across-candidate reader correlation.
Standardize each reader within the slate. Use 4×4 histogram
bins from calibration-family foreign nulls and a fixed half
count per cell. Estimate each class and degradation density
relative to the same foreign null. No held label sets a bin or
density. Cross-fit across hashed recipient-family folds and
exclude calibration reference donors from held recipient families.

Factor true absence .00/.25/.50 independently of reader noise
scale .00/.60/.90. Add independent Gaussian noise to the two
readers at each scale with the retained signal coefficient
sqrt(1−scale²). Freeze 24 test worlds and their hash assignment.
Hold qids and the common decoy noise fixed across absence arms.
A second stress blends standardized right and raw fixed-right
foreign evidence equally, preserving residual true spectral
information and changing the degradation mechanism. It is held
out of calibration. Randomly add distinct large query baselines
to both reader views as an invariance control.

Fit blind simplex EM across six calibrated components on each
held cohort. Read the sum of posterior absence mass across
unknown degradation levels. Report an oracle-nuisance sensitivity
using the configured simulated noise level, and a clean-reader
only control. Require absolute median absence error ≤.08 on
every factorial cell and the foreign-blend stress. At fixed
true absence, require ≤.05 spread in median recovered absence
across calibrated degradation levels. No ranking labels or MRR
will be read unless this gate passes.

Predict the calibrated oracle-nuisance path better separates
degradation and absence than the clean-reader-only model (P=.75).
Predict the joint blind fit still fails the registered gate
(P=.85), especially on the foreign-blend stress. Predict exact
additive-offset invariance within 1e-9 (P=.99). Recovering
true absence with arbitrary per-query likelihood shifts would
invalidate the model. Record bounds on joint identifiability
rather than choosing a temperature based on external labels.

CPU floor one matched score projection and vectorized summaries
of 32-slot lists over frozen worlds. Forecast 6–45 CPU-s,
.6–1.7 GiB anon, two CPUs, 3 GiB cap. No new inference, combiner
fit, H2, GPU or board probe.
[Previous blind fit](2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md) ·
[Historical label shift](2026-11-09_legacy_test-time-prior-adaptation-on-stage-2-do-not-serve.md) ·
[Paired native donor evidence](2026-11-28_ranker-union_matched-formula-stack.md)
