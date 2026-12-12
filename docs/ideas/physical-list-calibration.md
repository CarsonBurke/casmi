---
idea: physical-list-calibration
title: Calibrate the evidence of one isomer against all its competitors
status: open
since: 2026-12-12
pitch: Predict the joint likelihood of the measured peaks and the disagreement pattern across the most plausible molecular drawings.
topics: neural-ranker, architecture, inverse
---

# Calibrate the evidence of one isomer against all its competitors

## Claim

An absolute gain in predicted likelihood matters differently when every close isomer explains the same peaks, when all strong spectral witnesses support a single drawing, and when they disagree with a large difference in catalogue prevalence. Learn these odds end to end from complete retrieval competitions. The ideal reader uses the variation shared by plausible drawings to infer which parts of the spectrum are reliable, recognizes which discriminatory measurements can resolve the remaining molecular alternatives, and emits calibrated probabilities over all these alternatives.

## Attempts

### 2026-12-12: Conditional evidence at the physical output

[Physical list calibration](../experiments/2026-12-12_discovery_physical-list-calibration.md) trains the molecular likelihood and query-relative decision layer together from scratch. Retrieval, calibration, exposure and neighborhood statistics are family-excluded.

Failure locus: pending
