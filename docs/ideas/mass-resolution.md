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
