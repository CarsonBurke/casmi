---
date: 2026-11-29
line: ideate-chem
arm: blind-cohort-empirical-bayes
status: completed
result: "Blind posterior loses exact issuance on H1 −.03737, NP500 −.11404, W1-e180 −.13389 and W1-NP −.06832. H1 tilt +.03634 [.02033,.05525] is identical to static synonym-only. All four deletion recoveries fail, as does complete SwapGuard (wrong .24424, rho .31721)."
topics: catalogue-prior, prior-shift, eval-protocol, c3-absent-truth, shortcut-leakage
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

### Archived feature basis and follow-up diagnostics

The registered fit uses six channels common to every supported
right acquisition tape. Raw PC literature, synonym, patent and
CID counts receive 1 + log(1 + count) mass. Each COCONUT or
LOTUS flag multiplies its channel mass by four. The archived
synonym count is a synonym annotation, so the preregistered
synthesis forecast has no literal measurement here. Comparative
scores use per-slate standardized and clipped log likelihood.

The nominal W1 populations retain 1,000 e180 and 250 NP owners.
Signed disjoint spectra and exact literal prior joins furnish
fits for 810/1,000 and 71/250. The noncovered observations remain
at their original issued ranks. H1 supplies 154 and NP500
500 fit owners. The original NP500 wrong feature join covers
9,629 common right/wrong nominations. Treat that result as a
common-support check and rebuild the complete official K64
control from the indexed raw catalogue.

The predeclared H1 prior-ratio tilt succeeds while the direct
posterior loses. Its fitted mass is almost entirely on synonyms.
Before the follow-up, predict that the fixed single synonym
channel reproduces every H1 issued rank improvement, with the
same diagnosis after deletion. If the rankings differ materially,
the fitted mixture adds evidence beyond choosing that channel.
Predict complete K64 guard still fails after adaptation given
the common-support wrong-score result. These are diagnostics
after the main outcome, and change no promotion thresholds.

## 2026-11-29 · Paired issued results

| Cohort | Exact v7-fix MRR@25 | Adapted posterior Δ [95% family interval] | Adapted vs equal channel weights at the same beta | Incumbent-rank prior-ratio tilt Δ |
| --- | ---: | ---: | ---: | ---: |
| H1 | .48523 | −.03737 [−.08892,+.01242] | +.07771 [+.04372,+.11591] | +.03634 [+.02033,+.05525] |
| H1, 25% deletion | .36787 | −.04474 [−.08759,−.00307] | +.04793 [+.02062,+.08275] | +.02388 [+.01163,+.03891] |
| NP500 | .82126 | −.11404 [−.14139,−.08733] | −.01830 [−.03039,−.00706] | −.00537 [−.00989,−.00164] |
| NP500, 25% deletion | .61900 | −.08386 [−.10759,−.06101] | −.01385 [−.02359,−.00516] | −.00386 [−.00778,−.00081] |
| W1-e180 | .78676 | −.13389 [−.15296,−.11493] | 0 | 0 |
| W1-e180, 25% deletion | .59202 | −.10259 [−.12017,−.08562] | 0 | 0 |
| W1-NP | .95724 | −.06832 [−.09919,−.03917] | 0 | 0 |
| W1-NP, 25% deletion | .71790 | −.04941 [−.07705,−.02323] | 0 | 0 |

No direct adapted posterior passes the registered gate. H1's
predeclared tilt is a real paired gain on an Orbitrap stress panel.
A fixed synonym-only channel reproduces **every issued slot** and
all 154 reciprocal ranks of that H1 tilt, with and without
deletion. Its static NP500 gain is −.00187 [−.00476,+.00016].
The H1 result therefore prices a static synonym correction in
this exact intervention. It supplies no numerical benefit from
fitting a mixture once that channel is chosen. Prior work also
found H1 gains from changing fixed counts.
[Fixed-counterfactual cap](2026-11-28_ideate-prior_fixed-counterfactual-cap.md) ·
[Exact static-channel comparison](../../data/tmp/cohort_eb_20261129/static-tilt.json)

The exact-drawing join permits at least two matched issued
slots on 153/154 H1, 336/500 NP500, 731/1,000 e180 and
71/250 W1-NP owners. Both arms retain unsupported slots and all
of their owners. The primary replay tests ordering within
existing lists. It cannot recover an omitted key.

## 2026-11-29 · What the unlabelled objective identified

| Cohort | Profiled beta | Fitted channel mass | Realized deletion increase in absent fraction | Fitted increase |
| --- | ---: | --- | ---: | ---: |
| H1 | 4, upper boundary | Synonyms ~1.000 | .22727 | .00000 |
| NP500 | 4, upper boundary | COCONUT .840, literature .160 | .23858 | .00000 |
| W1-e180 | 0, lower boundary | Flat objective at initial equal weights | .13827 | .00000 |
| W1-NP | 0, lower boundary | Flat objective at initial equal weights | .26761 | .00000 |

The NP500 deletion fit shifts COCONUT mass from .840 to
.774 while absent mass stays zero. H1 stays on the same
synonym channel. Both W1 fits choose beta zero with the same
flat, nonidentified mixture. Their displayed .14286 absent
mass is the initialization. A uniform in-list prior and the
absent branch are identical mixture columns under this
permutation-reference likelihood. Reassigning all absent
mass to the duplicate changes the log likelihood by zero.
The archived evidence has no absolute query-level calibration
to separate these two causes. The test does not address a
separately calibrated missing-truth density.

The point forecast on the direct gate and the NP-origin
weight direction hold. All four fitted absence shifts miss
the intervention by more than .08. The synthesis forecast
cannot be evaluated with the archived synonym field. CPU
preparation used 3.57 scoped seconds and .36 GiB anon. The
ten fits together used 1.13 scoped seconds. No weights were
tuned on rank labels, and every fitted posterior was sealed
before reading outcome files.
[Preparation](../../data/tmp/cohort_eb_20261129/prepared.json) ·
[Blind fits](../../data/tmp/cohort_eb_20261129/fitted.json) ·
[Paired results](../../data/tmp/cohort_eb_20261129/report.json)

## 2026-11-29 · Complete NP500 SwapGuard

The indexed unmasked structure table supplies all 39,945
distinct standard drawing/formula coordinates across the two
official K64 slates. No provenance feature uses a spectrum or
library similarity. The original physical likelihood, rank
tail and paired evaluation stay intact.

| K64 scorer | Correct MRR@25 | Wrong MRR@25 | Median common-row rho |
| --- | ---: | ---: | ---: |
| Stock Forward-v4.0 | .59727 | .09589 | .20140 |
| Same beta, equal occurrence weights | .67900 | .27569 | .27747 |
| Cohort adapted occurrence weights | .65967 | .24424 | .31721 |

Both occurrence arms fail the wrong MRR ≤ .100 and rho ≤ .25
gates. Every condition uses the same 500 owners and exact
24,787 nominated rows per lane. The null guard flags reliance
on occurrence, even with spectroscopy-free prior inputs and
a clean stock scorer. Job 30322 used 9.74 scoped CPU-s and
1.09 GiB anon. [Complete guard](../../data/tmp/cohort_eb_20261129/full-guard.json)

The direct posterior fails on all four intact and deletion
panels. Preserve the H1 ordinal tilt result as a local
static-prior diagnostic. Neither the NP500 result nor the
absence calibration supports a cohort-wide deployment.

Failure locus: objective and inputs. Conditional likelihood
gives poor temperature and absent-mass identification with
these tapes. The positive H1 ordering change is reproducible
without a cohort fit after fixing its selected channel.
