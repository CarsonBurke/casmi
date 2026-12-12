---
idea: ambiguous-measured-choices
title: Move measured choice supervision toward ambiguous retrieved alternatives
status: open
since: 2026-12-11
pitch: Estimate how difficult each measured competition would remain over repeated noisy observations and rival proposals. Train under those observable probabilities while preserving the complete alternative set.
topics: training-recipe, shortlist, prior-shift
---

# Move measured choice supervision toward ambiguous retrieved alternatives

## Claim

A physically measured scan can supervise a decision about alternatives even when a different proposal process supplied them. Estimate how often its competition would remain unresolved if the measurement or rival list changed. Train over complete choices with label-independent emphasis on those recurring ambiguities. Separate pressure to discriminate close proposals from selection on a failed prediction. Include missing answers and explicit support diagnostics whenever the candidate distribution permits. At best the same training procedure can adapt to new proposal laws without labeled examples of their terminal decisions.

## Attempts

### 2026-12-11: Tilt complete measured choices by perturbing reported peak contributions

[Hard nominees](../experiments/2026-12-11_v35_hard-nominees.md) increased the unperturbed probability of a gap ≤1 among the raw leader and three uniform rivals from .10806 to .55277. Effective multiway scans fell from 13,730 to 3,468. On 530 independently judged ambiguous multiway scans the stable treatment changed MRR by +.001667 [−.000525,+.004807] and NLL by −.006364 [−.009927,−.002510]. On 845 development owners, ancestry-restricted RR25 changed by +.003994 [.000334,.008230], simultaneous [−.004404,+.012392].

Failure locus: training-signal

The measured competitions included the answer in every list. They had few observations with many closely supported retained alternatives. Even the most concentrated mixture of the stable latent event would yield only .68267 fresh four-way ambiguity versus .8361 Direct. A similar point estimate from raw gap weighting leaves the marginal contribution of perturbation uncertain. Future work should change the proposal law and explicitly model omission, then retest calibration on independent real alternatives.

### 2026-12-11: Recover authentic historical rivals without sacrificing the role boundary

[Retrieved training support](../experiments/2026-12-11_v35_retrieved-fit.md) preserves 188 original literal misses and identifies three more losses while certifying 469,645 of 730,520 archived candidates on 1,505 training owners. The same admission rule recovers 46 more answers at width 128 solely by removing competitors.

Failure locus: data

Canonical coverage and signed domain restrictions removed almost every generated alternative, yet retained nearly every answer. No complete historical choice survived. This can make a false source prior look like spectral discrimination. A complete comparison requires independent label-blind retrieval with equivalent chemistry verification for every route and every rejected alternative.
