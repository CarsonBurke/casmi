---
idea: reflected-ion-density
title: Predict a normalized spectrum from both ends of the mass axis
status: open
since: 2026-12-12
pitch: Learn a normalized atom-conditioned distribution of each ion with product and loss coordinates competing to explain the same observed mass.
topics: forward-model, neural-ranker, training-recipe
---

# Predict a normalized spectrum from both ends of the mass axis

## Claim

An ion at mass m is simultaneously an observed product and a disappearance of material measured relative to the precursor. A single latent variable selects which coordinate predicts this ion, reusing common fragments and common leaving groups across molecules. Both routes induce distributions on exactly the same set of detector readings. The model first predicts coarse mass, then asks the molecule which precise mass defect is possible at that mass. It can attend to different atom environments at each stage and for each abundance and acquisition. Train on real measurements irrespective of the alternative structures available to search. Compare a complete new molecular hypothesis to a listed one directly by their predictions of the measurements. A model of the joint observation can additionally condition on preceding emissions and their inferred charge and material transport, predicting the exact joint likelihood of an entire series.

## Attempts

### 2026-12-12: [Prism](../experiments/2026-12-12_discovery_atom-prism.md)

Hierarchical prediction with one new draw conditioned on acquisition and measured abundance.

Failure locus: pending

### 2026-12-12: [Atom prism](../experiments/2026-12-12_discovery_atom-prism.md)

41971/78/81 detector NLL on 4008 8.38981 vs 9.03109 product, 11.52595 reflected. W1 −.00268 [−.00568,−.00012], prospective +.00297 [−.00020,+.00618].

Failure locus: comparison. Normalized response on one genuine ion does not imply independence of nearby ions or calibration against incumbent log odds. Largest losses on NP500. No discrimination gain established on all five slates.
