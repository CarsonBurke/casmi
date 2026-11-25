---
date: 2026-11-25
line: bayes-posterior
arm: w1-mixed-evidence
status: completed
result: "Mixed-context three-state NLL .91048→.77765. Risk-priced strict W1 +.006494 [+.003841,+.009509], requested present −.004264 [−.009199,−.000606] and NP nonmember −.000019. Gate misses; rank result matches after raw-gauge correction."
topics: c3-absent-truth, shortlist, shortcut-leakage, retrieval-recall, eval-protocol
code: scripts/bayes_posterior/mixed_evidence.py
scratch: data/tmp/bayes_posterior_20261125/mixed/
---

## 2026-11-25 · Update source odds with evidence observed in the mixed bag

The [pre-beam source-mass relay](2026-11-25_bayes-posterior_w1-beam-calibration.md)
reduced absence NLL by .391 but removed much more rescue credit than it
saved in present-truth RR. Its Beta-smoothed hit probability is constant
for all active beams within a fold. In a mixed model call, relative
generated versus retained candidate evidence is observable on a shared
gauge. Test whether it can inform when a generated hypothesis is credible.

Reuse the original signed 550 W1 requests, 532 changed contexts, exact
candidate rows and 2,740 strict queries. For each changed request with
both sources scoreable, calculate generated minus retained incumbent
maximum spectral score and generated minus retained incumbent log-mean-exp
spectral score inside the existing mixed call. Both are invariant
to additive score gauge. Update prior absence with original z-minus-
logsumexp, top margin, entropy and the mixed maximum gap. Fit the
conditional finite-generated-hit probability among original absences
from the two mixed score gaps. Use ridge .02 for the updated absence
and .05 for conditional hit, with fit-fold standardization. Fit positive
spectral temperatures on original incumbent and generated scores within
the eligible fit folds. Rank original incumbent scores together with
the generated conditional distribution, retaining the full incumbent list.
There is no edit of the fixed pre-beam route or scorer.

A separate donor diagnostic adds maximum guarded pre-exact analog
similarity and its availability to the same absence fit. Authenticate
the underlying queried acquisition and archive guard, and leave missing
values explicit. The donor lane has zero exact-key truth references
at the archive's sealed audit. Expected ties use the canonical metric.

For the primary constrained arm choose a single generated log-mass
price from {0, .5, 1, 2, 3, 5, no beam} inside each outer fit using four
inner family folds. Maximize inner held RR gain under inner present
MRR loss at most .001 among changed requests. Ties favor the more
conservative price. Apply the chosen price unchanged on the outer
held predictions. The diagnostic posterior with zero price has no
such fitted constraint. A price moves only the generated source.
It sends withheld mass to the outside state for decision scoring.

**Prediction and decision.** The mixed maximum gap should help hit
calibration and recover more of the .12585 native absent-request credit
than the first model's .05587. Predict .004–.011 full strict W1 lift.
Use the existing +.008 point gain, positive paired 95% lower
bound, and requested present point loss ≤ .002 for a wider experiment.
Also require nonmember NP point loss ≤ .003. A failure keeps the new
policy off the wider tape. Read the corrected strict top-one control
from the first study and the new three-outcome NLL. The original top
550 excludes all unscored wider requests from any counterfactual claim.

**CPU budget.** Reuse authenticated beam input and prevalence summaries.
Work is one projected pass of the score families plus 25 shallow
fold fits with ≤532 eligible rows each and seven score-price checks.
The analytic floor is about 3 CPU-s and .50 GiB anon. Forecast
10–45 CPU-s and .75–1.4 GiB anon, two CPUs, 2.8 GiB cap, 100 s limit,
zero GPU. Numerical fixtures including strict expected ties require
3–12 CPU-s (floor 2), .45–.70 GiB anon (floor .32), no GPU.

### First read and score-gauge correction

CPU 26015 passed nine focused fixtures. CPU 26016 scored all 532
guarded changed contexts in 5.78 in-scope CPU-s and .92 GiB peak anon.
Three-outcome NLL is .91048 for the pre-beam fit, .77765 for mixed
evidence, and .77811 with added donor similarity. Initial full W1
lifts are +.007341 mixed, +.007364 with donor, and +.006494 with the
constrained price. Their requested present changes are −.014261,
−.014261 and −.004264. All miss the registered advancement criteria.

Review identified a rank metric dependence on numerical gauge. The
tie tolerance is relative to the magnitude of the supplied truth score.
The delivered ordering now uses raw incumbent scores unchanged and
maps generated log mass into that affine gauge. Convert the selected
price from natural-log mass units to the same rank gauge. This keeps
original incumbent ties even if no generator row intervenes. Apply
the strict leader protection in the raw gauge and retain generated
score order within the shift. Serialize the fold-fitted calibration
coefficients and normalization for reproducibility. Rerun the same
signed cohorts and fits with the same expected ranking decisions at
regularly separated scores. Forecast 5–12 CPU-s, floor 3, and .9–1.1
GiB peak anon, 1.8 GiB cap, two CPUs and 65 s, zero GPU.

### Final held-family movement

CPU 26023 passed ten focused tests. CPU 26024 used eight lease-s,
6.14 in-scope CPU-s and .87 GiB peak anon. The raw-gauge correction
leaves all three mixed-policy ranks unchanged. Ranked outcomes use
the native expected tie metric and the family bootstrap.

| Strict W1 policy | Overall change, 95% CI | Requested present change | Requested absent change |
| --- | ---: | ---: | ---: |
| Mixed evidence | +.007341 [.004261,.010869] | −.014261 | +.108364 |
| Mixed evidence and donor similarity | +.007364 [.004283,.010886] | −.014261 | +.108634 |
| Mixed odds with inner-held rank price | +.006494 [.003841,.009509] | −.004264 | +.084060 |

The constrained policy selects prices 2, 1, 2, 1 and 2 nats over
the five signed folds. On W1 NP nonmembers it moves −.000019
[−.000059,0]. On public nonmembers it moves +.007023
[+.002137,+.013535]. Its held present interval is
[−.009199,−.000606]. The preceding .001 inner harm limit does
not transfer to held families. Donor similarity contributes
little on this requested panel. The spectral source evidence is
informative for identifying a rescue, and incorrect promotions
still cost incumbent rank.

**Decision.** No candidate clears both +.008 overall and ≤.002
present loss. Open only the separately registered structural support
census on the wider requests. A lower penalty for NP nonmembers
does not establish a standalone ranking win against LightGBM.

[Initial read](../../data/tmp/bayes_posterior_20261125/mixed/read.json) ·
[Raw-gauge read](../../data/tmp/bayes_posterior_20261125/mixed-raw-gauge/read.json)
