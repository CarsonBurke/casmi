---
idea: mass-resolution
title: Allocate a fixed mass vocabulary around observable chemical distinctions
status: open
since: 2026-12-12
pitch: Learn where exact ion mass and its relation to the measured precursor change the molecular posterior, sharing resolution across molecules and instruments.
---

# Allocate a fixed mass vocabulary around observable chemical distinctions

## Claim

A uniform spectrum histogram spends many coordinates in chemically implausible gaps while merging different elemental compositions within common nominal masses. Allocate the resolving power to observed ions that separate structural explanations. Use an instrument-aware conditional spectrum representation that retains fractional defect, the matching loss, its measurement error and scan context together. Learn precision from repeatability and changes of posterior odds, so the same capacity separates many more hypotheses while remaining stable under measurement variation.

## Attempts

### 2026-12-12: Change only the fragment-mass partition and cross with direct local chemistry supervision

[38428](../experiments/2026-12-12_discovery_challenge-live.md) measured a frozen earlier model's dependence on line precision. [Fit-only mass cells](../experiments/2026-12-12_discovery_mass-grid.md) and [full training](../experiments/2026-12-12_discovery_mass-fit.md) test resolution separately from local molecular supervision.

Failure locus: pending

### 2026-12-12: Width in daltons versus sharing between acquisitions

[38468](../experiments/2026-12-12_discovery_mass-grade.md) lost .00837 vs Structure, even as 38434 allocated 96.03% of FIT m/z power to sub-.010 Da bins. [38457](../experiments/2026-12-12_discovery_ion-transfer.md) found a 10.9-fold rise in the weighted rate at which repeat peaks occupy distinct cells, plus provably indistinguishable peak-to-loss assignments. [38459](../experiments/2026-12-12_discovery_mass-live.md) did not resolve an improvement on the exposed historical 845. This attempt changed address allocation within the pooled representation. Continuous interaction and sharing between nearby measurements remain open.

Failure locus: inputs
