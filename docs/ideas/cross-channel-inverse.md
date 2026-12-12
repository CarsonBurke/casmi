---
idea: cross-channel-inverse
title: Learn relationships among spectral and structural features before their first sum
status: open
since: 2026-12-11
pitch: Resolve isomers by learning how fragments interact with losses and local chemical environments interact with connectivity while each source remains distinct.
topics: inverse, architecture, neural-ranker
---

# Learn relationships among spectral and structural features before their first sum

## Claim

A fragment can carry different evidence depending on which neutral losses accompany it. A shared atom environment can be diagnostic only because of the other environments at particular distances. Preserve these observations separately while constructing joint features. Teach the spectrum and structure encoders to agree on combinations that distinguish local alternatives. Their final dot product can still search a catalogue with one stored vector per molecule.

Representations with an early additive projection conflate different combinations whenever the individual changes cancel. Retaining products before that point lets the decision depend on the individual changes. For identification at the limit, preserve individual scan conditions and explicit attachment sites until each hypothesis has been compared with the alternative sites.

## Attempts

### 2026-12-11: Projected channel products in both encoders

[Local model](../experiments/2026-12-11_discovery_local-model.md) uses four channel groups in each tower and the same explicit fingerprint score, catalogue training objective and retrieval width as the prior inverse model. Synthetic checks verified that the extra interactions can resolve an additive collision and that a zero gain recovers the earlier architecture.

Failure locus: pending catalogue grade. The initial projection preserves channel identity inside a pooled input. This comparison cannot establish the value of unpooled scan identity, exact fragment assignments or explicit alternative sites.

### 2026-12-11: Correction after the first joint read

[Grade](../experiments/2026-12-11_discovery_local-model.md) .48794 vs .52845 on supplied-formula TRAIN receivers. Both-correct on matched close isomers fell 46 → 40 of 169. Loss grew in larger catalogues despite lower sampled training loss.

Failure locus: unexplained

Failure locus: the first implementation worsens competition with distant alternatives. The same linear input banks, three normalized products per tower and frozen support allow dependence on fitting examples. Separate the two product paths and test their role in the score. The result leaves explicit site conditioning and scan-level comparisons untested.

### 2026-12-12: Frozen-path intervention

[38238 and 38247](../experiments/2026-12-11_discovery_local-model.md) measured both interaction paths on fit and receiving rows at the same formula. Together they added 3.027 score units when preferring the fitting molecule to the receiving molecule on its own spectrum. They added −.004 on the reverse task. On 807 covered receivers facing rivals chosen by two simpler related models, disabling both interactions reduced first credit from 312 to 277. Inference scaling alone does not account for the whole loss.

Failure locus: training-signal. The fitted product paths disproportionately reward training owners. This leaves a test of using multiple independent model families to supply hard rivals during training, then comparing each complete scorer against every eligible alternative. The restricted comparison favors a distinct architecture when simpler model families share errors. Its direction does not overturn the full-catalogue result.
