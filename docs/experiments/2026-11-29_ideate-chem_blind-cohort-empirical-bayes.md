---
date: 2026-11-29
line: ideate-chem
arm: blind-cohort-empirical-bayes
status: planned
result: unknown
---

## 2026-11-29: blind-cohort-empirical-bayes (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before fitting or ranking

Use archived monoisotopic Forward-v4 evidence with a signed
SwapGuard pass, unlabelled candidate occurrence covariates and
the exact four H1, NP500, W1-e180 and W1-NP owner populations.
Select the same signed drawn candidates and physical spectra as
each score archive. Join exact v7-fix literal issued lists as an
independent baseline. The primary replay reranks only matched
issued slots. Keep unsupported slots and owners fixed and count
unreached truths as zero. Read fixed uniform channel weights,
equal-physics adapted weights, and an adapted/fixed prior-ratio
tilt as a diagnostic on matched slots. Exclude library similarity
and spectrum-dependent covariates from all priors. NP500 official
wrong spectra get their own blinded fit and fixed candidates.

Use a normalized exponential tilt of the archived within-query
likelihood score. Divide by the uniform-slot mean of the same
exponential. This specifies a conditional likelihood ratio under
an exchangeable permutation reference and fixes the otherwise
arbitrary query offset and temperature scale. Give the absent
branch likelihood ratio one. This tests exchangeable missing
truth, without claiming a calibrated density for genuine absence.
Fit mixture mass by monotone EM on the simplex for each frozen
beta in 0, .25, .5, 1, 2, 4, including the flat null at zero.
Profile the objective across beta and check boundary solutions.
Compare pi_C3 with realized absence only after the fit. A uniform
in-list prior would duplicate the absent term exactly and stays
out of the fitted occurrence basis. A second explicit flat
component demonstrates that invariance as a control.

For the 25% mixes, freeze a qid hash assignment independent of
spectral scores and remove metric-equivalent truth rows on the
selected quarter only, at the boundary between simulation and
blinded fit. Rescore neither spectra nor candidate retrieval.
Use comparable removed-truth incumbent/fixed lists for each
mix and retain all owners. The fit sees no truth keys, RR,
mask flags or other panel labels as covariates. The mixture is
a deletion stress and not genuine open chemistry.

Predict the primary adapted posterior fails the +.005 gain and
positive paired 95%-lower-bound gate on every panel (P=.75).
Predict NP-origin prior mass is higher on NP500 than W1-e180
(P=.70), and H1 fit tilts towards synthesis versus literature
(P=.55). Predict recovery of the 25% missingness intervention
fails the ±.08 change criterion on at least three panels (P=.80).
Unlabelled likelihood improvement and coherent occurrence
weights are insufficient for promotion. An improvement over
fixed weights that still loses to v7-fix is diagnostic only.
No retraining, GPU, H2, third-party weights or board scoping.

Floor is one signed score/prior projection and one optimizer
pass over six component marginal columns per beta. Estimate
15–100 CPU-s and 1–2.3 GiB anon for source join, plus <5 CPU-s
for prepared fitting. Queue 2 CPU slots and 4 GiB where needed.
[Prior-attribution result](2026-11-28_ideate-prior_release-attribution.md) ·
[Frozen issuance](2026-11-29_ideate-chem_frozen-issued-cell-panel.md) ·
[Idea source](../../data/tmp/neon_ideation_20261129.md)
