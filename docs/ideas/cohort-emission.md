---
idea: cohort-emission
title: Learn the cohort prior by predicting independent acquisitions
status: open
since: 2026-12-12
pitch: Use genuinely separate acquisitions to identify a shared selection law without target labels, then transfer it to each other molecule.
topics: catalogue-prior, forward-model, instrument-shift
---

# Learn the cohort prior by predicting independent acquisitions

## Claim

Use one acquisition to propose a distribution over structures. Let each structure predict the next acquisition. Which population prior makes the remaining measurements most probable, integrating over identities rather than assigning the best structure as a label? Learn this on the rest of the cohort and apply the inferred prior when reading every scan of a target. Shared parameters capture catalogue prevalence, scaffold and substituent frequencies, preparation and instrument effects. One informative molecule can resolve a selection ambiguity on a second molecule with a weaker spectrum, even when the two compounds do not share fragments. The ideal model includes a normalized novel-structure process and an observation law for each acquisition so absent entries are never forced into the nearest known identity.

## Attempts

### 2026-12-12: [Held acquisitions](../experiments/2026-12-12_discovery_cohort-emission.md)

42004 corrects 4/4 artificial tilts on 1804 held measured choices to .97265. W1 609 eligible, predictive and identity gradients disagree on 4/4 axes, no change from .78051.

Failure locus: comparison. Success in measured blocks does not establish alignment on W1 slates, which include many near-duplicates selected with all measurements.
