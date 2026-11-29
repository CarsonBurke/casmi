---
date: 2026-11-28
line: ideate-chem
arm: mass-error-coherence
status: completed
result: "Common-ion ppm shift qualifies 464/1178 W1, 17/58 H1 and 136/475 NP500 physical pairs. Corrected W1 physical direction −.00085 [−.00651,+.00438], NP500 signed paired direction .000 [−.261,+.273], sign-flipped offset acts at least as well. No truth-directed sign switch on 349/78/118 native losses. W1 adjusted coherent-shift eligibility +.02068–.02331, observed truth-crossing oracle zero."
topics: forward-model, np-chemistry, eval-protocol
---

## 2026-11-28: mass-error-coherence (ideate-chem)

### Predictions before reading the mass-error contrasts

Generic expert motifs lost on observable coverage. Four broader
hypotheses follow:

1. **Calibrate from independent common ions.** Product centroid
   deviations share a scan calibration error. Learn no coefficients
   from labels. Split identical assigned product hypotheses in two,
   use the median signed ppm of one half to predict the other, and
   score only non-anchor, candidate-differential products. Predict a
   detectable common shift for fewer than 15% of W1 physical owners,
   and <+.02 adjusted native-loss coverage when a corrected margin
   must actually reverse an uncorrected margin. The interesting
   signal is a paired positive direction on H1 or NP500 even if the
   W1 gate fails. Higher-throughput model inference would be premature.
2. **Read heavy isotope identity before abundance.** Carbon transfer
   had no unique NP carbon assignments among 4,251 common bases in
   the earlier top-two C2 audit. A different experiment would use
   carrier-consistent sulfur/halogen satellites to distinguish two
   close heteroatom assignments. First establish exact ambiguity
   coverage over the whole loss pairs. Existing motif probe has zero
   active fragment-halogen votes.
3. **Use cross-carrier calibration as a consistency check.** Shared
   exact product ions across proton and sodium acquisitions can
   reveal whether a precise side fragment is an artefact of
   carrier assumptions. The sibling coverage audit reports only
   15/193 clean z_np recordable carrier contrasts. This is a
   conditional instrument-identification check. It has weak reach
   headroom by itself.
4. **Model candidate differential alternative paths.** A learned
   reader should integrate a common physical calibration state and
   justify both ion identities using actual charge and hydrogen
   donors. A named hydrogen-donor geometry can be tested without
   repeating generic H-shift scoring. The known H-shift random-peak
   comparison needs specific constraints before another test.

Prioritize #1 for an acquisition-diverse read at low CPU cost.
Earlier pointwise precursor-conditioned calibration did not improve
the archived Forward fusion. It has a different anchor and does not
require the shift estimated from competing structures' common
products to predict an independent holdout. Earlier equal support
compared per-ion kernels. The new test measures a shared residual
before reading the truth-vs-rival margins. Require four common
high-resolution product ions, two anchor halves, ≥.5 ppm common
shift in absolute magnitude, agreement of the two half estimates
within one ppm and at least 20% improvement in cross-predicted
median absolute error. The narrow kernel uses a 1 mDa floor or
2 ppm with a 4 mDa ceiling. Read raw, shared-anchor corrected and
sign-reversed-offset placebo. Any candidate route valid for both
calibrations uses the same centre and carrier. Evaluate signed
NP500 right/wrong and matched foreign W1/H1/NP500 bags when
available. Use exact prior and V4 margins from the earlier pair
assay, with strict losses separate from physical pairs.

Forecast 12–60 CPU-s (floor 5 CPU-s for one gathered table per
candidate and reliable scan), .35–1.4 GiB anon, two CPUs and 3 GiB
cap. No fitting, GPU, H2, new V4 exposure or pretrained weights.
Discard this bounded comparator when all evidence of preference
is below the .02 opportunity gate or the sign-reversed offset
performs as well.

### Outcome

The split common-anchor checks detect coherent mass error more often
than predicted. Covered complete cached fragment tables were
1,124/50/441 physical and 325/70/109 native-loss pairs on W1/H1/NP500.
Use cached monoisotopic fragment formula masses with ±2 H and explicit
[P+H]+, [P−H]−, [P+Na]+, [P+NH4]+, and [P+Cl]− carriers where
appropriate. Ammonium loss and chloride release have respective
protonated and deprotonated routes. A common anchor is an identical
nearest predicted mass on both candidate drawings, within 8 ppm
with the selected mass floors and caps. The remaining non-anchor
peaks receive the same narrow kernel in each arm. Each view must
qualify independently. A scan-ineligible view abstains.

| Physical roster | Coherent shift bags | Median abs shift, ppm | Median per-bag cross-predicted anchor MAE raw → centered, ppm | All-owner direction change [family-bootstrap 95%] |
| --- | ---: | ---: | ---: | --- |
| W1 | 464/1,178 | 3.11 | 3.24 → .90 | −.00085 [−.00651,+.00438] |
| H1 | 17/58 | 2.22 | 2.25 → .98 | −.0172 [−.0546,.0000] |
| NP500 | 136/475 | 2.90 | 3.37 → 1.27 | +.00842 [.0000,+.02119] |

Reduced held-anchor error is partly a consequence of its inclusion
criterion. It estimates the prevalence of *qualifying* internal
coherence and gives no instrument lock-mass certificate. The split
median admits 39.4% of physical W1 owners, exceeding the 15%
prediction. Half-anchor noise and co-isolation among both candidates'
permitted formulas remain alternative causes of a coherent offset.
The valid target is directional preference of independently held
ions.

The NP500 right and signed wrong views both qualify on 22 physical
owners. Their paired difference in correction-induced truth
direction is .000 [−.261,+.273]. Reversing the correction gives
+.0909 [.000,+.250] on that subset and +.01684
[−.00218,+.03830] over all 475 right physical owners.
Neither supports a specific benefit of the correction. The
W1/H1/NP500 matched-foreign comparisons have 49/5/10 jointly
qualified physical owners and zero centered differences.
The 18 W1 and 30 H1 coherent-shift native losses with exact V4
and synonym comparators contain six and five cases where both
cues oppose truth or tie. The correction has zero favorable
sign switches in these strata.

The native loss roster gives 78/33/37 eligible shifts on
W1/H1/NP500. Across the 349/78/118 original same-formula losses
the correction moves only one W1 and one H1 pair, both against
truth. Perfect use of the W1 eligible population gives +.03081
gross, or +.02068–.02331 with zero hidden-absence transfer.
Actually crossed positive margins have zero gross rescue
oracle. This matches the observed-switch gate prediction and
disagrees with the positive held direction hoped for H1 or NP500.
The sign-reversal negative control also fails to establish
directional specificity. No model work follows from this
calibration recipe.

MLQ 29876 used 3.76 scoped CPU-s and .245 GB peak anon with
2.85 GB including file cache. There was no new mass table, fit
or GPU call. [Reducer](../../data/tmp/ideate_chem_20261128/mass_error.py) ·
[Paired read](../../data/tmp/ideate_chem_20261128/mass-error-summary.log) ·
[Source binding](../../data/tmp/ideate_chem_20261128/mass-error-audit.json)

Failure locus: objective. Correcting qualified anchor error is
observable. The downstream exact-mass preference rarely changes,
and sign reversal gives at least as much apparent NP500 benefit.
