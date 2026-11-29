---
idea: nuisance-marginal-prior
title: Marginalize collection and assay selection in structure priors
status: open
since: 2026-11-28
pitch: Integrate uncertain sample and assay mechanisms before transferring structure occurrence odds.
---

# Marginalize collection and assay selection in structure priors

## Claim

Marginalize the collection, compound family and assay selection mechanisms that determine whether a molecule reaches the instrument. Infer those mechanisms from independently measured query metadata and reproducible class evidence. Transport occurrence odds across collections while retaining probability for unknown collections and chemistry.

## Attempts

### 2026-11-28: Context gate and board mix

Failure locus: inputs. Acquisition polarity and carrier do not identify whether to attenuate the learned prior. Fixed archive-rank tempering loses .03357 W1 and .06221 H1. A fixed gate on the exact archived release/nopop blend loses .01284 W1. The visible 400 bags are Enveda-180 training copies and only support an instrument/poststratification sensitivity. Structure occurrence under a distinct sampling process remains unidentified. [Context tilt](../experiments/2026-11-28_ideate-prior_fixed-shelf.md) · [Matched blend](../experiments/2026-11-28_ideate-prior_matched-nopop.md)

### 2026-11-28: Spectrum-selected broad chemistry class

Failure locus: inputs. Even giving the exact broad graph class for each truth raises W1 top-eight MRR by at most .00495, or .00389–.00417 with zero genuine-absence transfer. The copy-closed donor rule loses .00330 W1. The mass/ion placebo is inconclusive and valid exact-formula controls are rare. Class tags need to distinguish competing isomers, with physical witnesses more specific than coarse family. [Held class replay](../experiments/2026-11-28_ideate-prior_donor-class.md)

### 2026-11-28: Joint class and acquisition mixture stress

Failure locus: data. Neither acquisition proxy, combined in any joint distribution with the given class marginals, brings any of the eight frozen prior corrections to +.02 using fixed W1 cell means. The best broad-registry case is +.01811 and lacks H1/capped transfer. Variable acquisition composition alone is insufficient to explain the portability failure. [Mixture bounds](../experiments/2026-11-28_ideate-prior_joint-mixture.md)

### 2026-11-28: Use the broad spectrum class only to choose a prior dose

Failure locus: inputs. The copy-closed natural class gate cannot consistently select which catalogue prior transfers. W1 −.00147, H1 −.00440 and NP500 +.00389, with no precise positive right-minus-shuffled class contrast. Broad graph classes do not identify the sample selection mechanism. [Class-conditioned replay](../experiments/2026-11-28_ideate-prior_class-dose.md)

### 2026-11-28: Bound observable gates over exact full-shelf prior actions

Failure locus: inputs. Full native frozen-tree input changes give up to +.02677–.02915 W1 ordering gain at hindsight with zero hidden-absence transfer. Adding the six-registry action raises the unrestricted oracle to +.03326–.03640. The best one-threshold gate on score margin, registry concentration, popularity or acquisition count reaches only +.01254–.01323. No known label-free selector reaches enough correct decisions. [Full-shelf counts](../experiments/2026-11-28_ideate-prior_full-shelf-counts.md) · [Gate envelope](../experiments/2026-11-28_ideate-prior_gate-capacity.md)
