---
idea: conditional-prior-odds
title: Separate occurrence odds from incremental spectral evidence
status: open
since: 2026-11-28
pitch: Separate occurrence from residual likelihood and combine the two on the metric key.
---

# Separate occurrence odds from incremental spectral evidence

## Claim

Rank each metric key by its occurrence odds times the incremental likelihood of the spectrum under the sampling and acquisition process. Cancel source and structure prevalence already learned by the reader with a matched null, and account for dependent evidence across readers. A shared scale lets retrieved and written structures compete and lets well resolved spectra override popularity.

## Attempts

### 2026-11-28: Rank-based product and muted release

Failure locus: inputs. Percentile ranks are uncalibrated and reuse evidence that can reflect the frequency of a structure. The fixed reader × popularity product loses .24652 on W1, and its residual form loses .00681. They show stronger H1 directions with incompatible transfer. An oracle scalar blend of held full and nopop legacy model ranks gives +.01901–.02099 assuming zero hidden-absence transfer, before any harm. Different evidence, such as a matched candidate-independent null and a spectrum-conditioned likelihood contrast, is needed. [Fixed product](../experiments/2026-11-28_ideate-prior_fixed-shelf.md) · [Mixture capacity](../experiments/2026-11-28_ideate-prior_matched-nopop.md)

### 2026-11-28: Exact drawing support in native foreign acquisitions

Failure locus: comparison. The official NP500 foreign archive has four eligible common truth drawings, all already first in their available formula slots. The subtraction loses .00150. The closest distinct-family same-winning-formula plus ion matcher has zero qualified owners. A released-score likelihood decomposition needs matched full candidate coverage. [Native wrong acquisition](../experiments/2026-11-28_ideate-prior_common-drawing-null.md)

### 2026-11-28: Dampen the actual v7-fix catalogue contribution

Failure locus: comparison. The exact deployed TreeSHAP catalogue arithmetic reproduces raw scores to <2e-14. Its half-damping loses .02371 W1 and .03333 H1. Even a truth-aware damping choice gives only +.00900–.01125 in top-five formula slots after absence sensitivity. A true likelihood ratio would change which evidence enters the posterior. [Exact deployed attribution](../experiments/2026-11-28_ideate-prior_release-attribution.md)

### 2026-11-29: Fit occurrence channels to an unlabeled cohort

Blind mixture weights with stock Forward-v4 on the signed
exact issued shelves lose to v7-fix on H1, NP500, W1-e180 and
W1-NP. The H1 ordinal prior-ratio tilt gains +.03634
[+.02033,+.05525]. A fixed synonym channel produces the same
ordered lists. All four deletion recoveries fail. Adapted
NP500 K64 wrong-view MRR is .24424 and median rho is .31721.
[Experiment](../experiments/2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md)

Failure locus: objective and inputs. The exchangeable
conditional reference cannot distinguish the absent channel
from a uniform candidate prior. The archived reader has no
separately calibrated missing-truth density.

### 2026-11-29: Calibrate a common null and vary reader noise independently

The signed NP500 right/foreign experiment uses fixed-width
slates, family-cross-fitted densities and sealed factorial
cohorts. At true zero absence, estimates rise from .078 with
clean scores to .925 under strong Gaussian noise and .836
under a foreign-spectrum blend. Additive offsets leave
estimates invariant. Direct optimization after EM confirms
the recovery failure. The ranking gate stays closed.
[Experiment](../experiments/2026-11-29_ideate-chem_common-null-absence-recovery.md)

Failure locus: inputs and objective. A common null addresses
score offsets. The summary statistics retain too little
information to separate misses from degradation.

### 2026-11-29: Restore exact catalogue annotations on masked C3 rows

On the signed v7-fix W1 C3 issue, reinstating catalogue
metadata with the archived reader evidence resolves 86
of 376 old in-list losses, +.02028 [.01663,.02392]
nominal weighted RR. Of the original .08544 ordering
ceiling, .08279 is on PubChem-present masked truths.
[Counterfactual](../experiments/2026-11-29_ideate-chem_c3-membership-counterfactual.md)

Failure locus: comparison. The W1 intervention deletes
catalogue truths before ranking. Correcting the metadata
on existing scored rows identifies a large simulation
effect but leaves retrieval and writer availability
effects unmeasured. Native board C3 is defined by
PubChem absence.
