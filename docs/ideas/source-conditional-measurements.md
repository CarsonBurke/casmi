---
idea: source-conditional-measurements
title: Learn once per measured acquisition through a set of chemically plausible labels
status: open
since: 2026-12-12
pitch: Estimate what one physical measurement teaches through structural features shared by all plausible identities, weighted once per independent recording.
topics: inverse, training-recipe
---

# Learn once per measured acquisition through a set of chemically plausible labels

## Claim

An open-library recording can appear under several chemical names because an extraction contains unresolved analogues, an annotation is indirect, a stereo-free convention merges spellings or multiple spectra are deposited as one. For every such acquisition model annotation as partial observation of structural identity. Train one inverse against the set of physically plausible labels and maximize the sum of their probabilities. Where distinct names share a motif, the signal supports that motif. Where plausible names disagree, supervise only the features with independent support, letting finer detail be estimated from other evidence. Deduplicate the acquisition and propagate every owner's custody constraints to the whole event. Use orthogonal recording provenance and instrument information to track what transfers across sources. Evaluate on acquisitions whose records, aliases and owner labels are completely absent from the training split, with separate estimates across the measured chemistry distance to the nearest reference. This turns chemically diverse underresolved records into supervision at the level they actually identify.

## Attempts

### 2026-12-12: What does the external contradiction alarm remove?

[Measurement census](../experiments/2026-12-12_discovery_source-conditional-measurements.md) checks how much collision means one recorded spectrum attached to many names and how much support is lost in transitive chemistry closure.

Failure locus: pending

### 2026-12-12: Count exact ambiguous lists before opening a learning role

[39055](../experiments/2026-12-12_discovery_source-conditional-measurements.md) recovers 19,633 distinct same-formula native peak lists with multiple labels under direct custody and complete contradiction-cluster support. Their 87,831 name entries share mean 32.33 Morgan2 bits. In the unambiguous cohort, direct scaffold overlap explains 7,270 of the 10,342 losses after direct masks and before acquisition screening.

Failure locus: training-signal. The single-label assumption on physically replicated records. This tally pre-dates a physical disjointness proof for the broader donor pool and does not establish predictive value.

### 2026-12-12: Separate isolated transfer test

[Multiplex transfer](../experiments/2026-12-12_discovery_multiplex-transfer.md) checks the source assignment process and tests corroboration by independent measured fragment masses, with acquisition and exact-chemistry disjointness.

Failure locus: pending
