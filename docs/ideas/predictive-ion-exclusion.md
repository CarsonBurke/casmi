---
idea: predictive-ion-exclusion
title: Predict each ion against the rivals supported by the other ions
status: open
since: 2026-12-12
pitch: Score an ion by how surprising its inferred chemical origin is under all the other measurements.
topics: architecture, inverse, neural-ranker
---

# Predict each ion against the rivals supported by the other ions

## Claim

A fragment can make a proposed molecule seem inevitable by deciding its own comparison group. Predict every observation before using it, from the ensemble of plausible structures conditioned on the other measurements, and track how the prediction changes when the ion is added. The most useful evidence can be a weak but independent witness or a contradiction to several intense shared peaks. The same operation can extend to leaving out whole ion families or replicates, so that a repeated signal is judged independently of all its copies.

## Attempts

### 2026-12-12: Remove one direct physical likelihood factor

[Predictive ion exclusion](../experiments/2026-12-12_discovery_predictive-ion-exclusion.md) estimates per-observation likelihood ratios for each same-formula decision while retaining retrieval, reliability and pair transition evidence. Compare a reference distribution which already contains the observation.

Failure locus: pending

### 2026-12-12: Small point effects over matched list calibration

[41259/61/63/64](../experiments/2026-12-12_discovery_predictive-ion-exclusion.md) external predictive vs matched list +.00105 historical and +.00022 prospective, vs inclusive +.00221 and +.00067. All paired simultaneous bands include zero. Restored old scalar for all comparisons after the concurrent same-objective physical fit diverged numerically.

Failure locus: inputs. Removing a single direct factor leaves its effects on adjacent rates, retrieval, reliability and transitions. This experiment cannot isolate independent information from correlated families of peaks.
