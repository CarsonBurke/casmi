---
date: 2026-11-29
line: ideate-chem
arm: common-null-absence-recovery
status: completed
result: "Common-null blind EM fails absence recovery. At true zero absence, estimated .078/.042/.925 across Gaussian noise 0/.60/.90 and .836 with a foreign-spectrum blend. Exact optimizer changes medians by at most .01182. No ranking read."
topics: prior-shift, c3-absent-truth, eval-protocol, instrument-shift, shortcut-leakage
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

### Numerical follow-up after the recovery gate

Large noise reaches the EM iteration cap. Before checking a
second optimizer, predict that direct constrained maximization
changes the reported median absent masses by less than .04 and
does not rescue the gate. Hold the original densities and blind
cohorts fixed. For a representative world nearest each measured
median, grid-profile absence with a likelihood drop of 1.92 to
display compatibility conditional on the estimated densities.
This is a numerically replicated objective and neither an
external interval nor a refit to absence outcomes.

## 2026-11-29 · Blinded recovery results

All 500 signed query identities have exact-matched native
drawings across right and foreign observations. The complete
fixed-width protocol admits **324 naturally reached owners**
for factorial deletion and **414 untouched owners** for
the natural-slate check. Each fold calibrates on 246–274
recipient owners and 194–229 foreign-reference owners after
excluding held-family donor acquisitions. Every synthetic
profile uses 24 frozen worlds. Width stays 32 in every arm.

| Reader condition | True absence 0 | True absence .25 | True absence .50 |
| --- | ---: | ---: | ---: |
| Gaussian noise .00 | .078 | .288 | .515 |
| Gaussian noise .60 | .042 | .165 | .411 |
| Gaussian noise .90 | .925 | .957 | .976 |
| Half right, half foreign raw donor | .836 | .854 | .878 |

Entries are median inferred absence fractions. At true zero
and noise .90, the 10th–90th percentile across worlds is
[.239,1.000]. The maximum absolute median error is .925.
At fixed absence, dose-induced changes span .882, .792 and
.564, above the .05 gate in every column. The unseen foreign
blend is assigned about .90 weight to the clean-reader
components. Its errors cannot be interpreted as an increase
in true candidate misses.

The oracle supplying the Gaussian dose improves median
absolute error across the nine factorial cells from .500
for clean-only calibration to .058. Even that oracle estimates
.518 absence at dose .90 and true zero. Under unknown dose,
the fit correctly assigns .981 mass to the highest dose
in that cell and still estimates .925 absence. On the natural
archive, the joint fit estimates .300 absence and the
measured shortlist miss rate is .217. These support a failure
of class separation after degradation in addition to mode
mismatch on the foreign blend.

Offsets up to ±5,000 per query and reader change the
standardized summaries by at most 2.95e-12 and change
inferred absence by exactly zero. The reference corrects
the additive-score ambiguity. The six calibrated density
columns remain ill-conditioned, with condition numbers
202–714 across the five folds. Direct constrained
maximization changes the largest cell median by .01182,
confirming the failed gate despite EM's iteration cap.
At true zero and .90 noise, the representative world's
conditional likelihood profile spans [.225,1.000].
At true zero under the foreign blend it spans [.700,.925].
Both spans use a log-likelihood drop of 1.92 on a .025 grid.
They condition on fixed estimated densities and do not
represent external confidence intervals.

The gate fails before ranking. No ranking MRR, 240k
combiner, GPU inference or H2 data were used. CPU work
was .32 scoped seconds for preparation, .84 for EM and
.17 for the direct optimization check. These experiments
use shortlist absence at a fixed width and leave absence
from the true catalogue outside the tested scope.
[Blinded inputs](../../data/tmp/common_null_eb_20261129/prepared.json) ·
[Sealed fits](../../data/tmp/common_null_eb_20261129/fitted.json) ·
[Recovery results](../../data/tmp/common_null_eb_20261129/report.json) ·
[Profile and optimizer check](../../data/tmp/common_null_eb_20261129/optimization-check.json)

Failure locus: inputs and objective. The verified common
reference removes offsets, but these calibrated score
statistics do not identify candidate absence independently
of reader reliability.
