---
date: 2026-11-20
line: legacy
arm: stage-1b-blocker-selection-normalized-ion-support-and
status: legacy
result: above-minus-below annotated sqrt-intensity coverage +.046 [.013,.080] NP, +.037 public, +.096 Enveda-180, vanishing (-.002/+.005/+.008) at one cut exact H; uniform-bin noise model on NP truths +.018 [-.095,+.140] pair credit
topics: ranker-gbdt, formula-adduct, spectrum-density
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20810 at b2b89c7b
---
### 2026-11-20 · Stage 1b blocker selection, normalized ion support and neutral-loss overlap · completed

On W1-failed true-formula C2 lists, above-minus-below broad-fragment coverage remained positive after matching rivals within each query on generated, guided, library and curated-NP flags. Equal-query differences in annotated square-root intensity were +.046 [.013,.080] on NP examples, +.037 [.023,.053] on public and +.096 [.074,.117] on Enveda-180, with 19/150/89 matched queries. At one cut with exact H the differences were −.002/+.005/+.008. Among rivals below or tied with truth at guided stage one, stage-two promotions exceeded those staying below by .043/.034/.131 in broad coverage. This tests ordering on archived shortlists with sampled below-truth controls. [Selection protocol and receipts](data/tmp/toys_20261119/astra/challenge_blockers/ion_support/RESULT.md)

On 31 NP blocker queries (30 formulas, 154 distinct rival keys), uniformly allocating signal mass across occupied .01 Da bins with .20 uniform background changed truth pair credit from .420 to .438 (paired Δ +.018 [−.095,+.140]). On 634 sampled below-or-tied rivals from 32 queries it changed .502 to .596 (+.095 [+.043,+.162]). The calibrated noise grid gave blocker credit .462 [.310,.617]. [Complete-bin model and calibration](data/tmp/toys_20261119/astra/challenge_blockers/ion_support/uniform/RESULT.md)

Of all square-root intensity on the 31 NP truths' 83 scans, .5074 was explained by the base generator, .2151 had no subformula annotation and .2775 was annotated but beyond base support. Stage 1c's ordered fragment-minus-one-neutral assignment ranges from .0895 to .1812 depending on precedence (.1222 archived). Extending the base vocabulary to the full union raises truth and rival coverage to .6886 and .6954. Truth pair credit moves .377 to .342, Δ −.035 [−.181,+.106]. A 3 mDa primary annotation floor in place of the implemented 2 mDa, at fixed 20 ppm, admitted a further .0232 of all weight, including .0132 already reachable by base fragments. These mass compatibilities and rankings apply to known-formula NP failures. [Peak assignments](data/tmp/toys_20261119/astra/challenge_blockers/ion_support/causes/RESULT.md) · [Full neutral-loss union](data/tmp/toys_20261119/astra/challenge_blockers/ion_support/causes/union.json)

