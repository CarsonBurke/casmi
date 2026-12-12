---
idea: split-moment-inverse
title: Recover chemistry from cross-acquisition second moments
status: open
since: 2026-12-12
pitch: Estimate the chemical similarity of molecules from independent acquisition pairs and make any spectrum retrieve in that geometry.
topics: inverse, instrument-shift
---

# Recover chemistry from cross-acquisition second moments

## Claim

Learn a molecular space from the component of the spectral geometry reproducible across acquisitions. A single scan's squared error contains both its deviation from the mean and the measurement variance. The product of corresponding errors on conditionally independent measurements eliminates the variance term in expectation. Across a library of partially observed pairs this identifies distances between their hidden response distributions. Transfer the geometry to the full catalogue through the molecular network so a test query needs just one acquisition.

## Attempts

### 2026-12-12: Products of errors on complementary bundles

[Split moment](../experiments/2026-12-12_discovery_split-moment.md) compares the regularized quadratic and cross moment against a one-view penalty.

Failure locus: pending.
