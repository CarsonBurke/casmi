---
idea: retrieval-occupancy
title: Read missing ions against an acquisition-specific expectation
status: open
since: 2026-12-12
pitch: Infer which ion bins should have been visible in this acquisition and compare their observed presence, absence and strength to that expectation across every candidate.
---

# Read missing ions against an acquisition-specific expectation

## Claim

Give a candidate credit for predicting the particular trace ions that survive this observation process, and penalize it for evidence that should have been detected but is absent. Model the observation process conditional on charge, instrument, coverage and acquisition regime. A common product ion that is easy to see has little positive surprise but carries strong negative evidence when missing. A rarely observable ion has the opposite asymmetry. Estimate the full pattern of deviations from a condition-specific population and let candidate comparison read it alongside actual intensities. This can retain weak diagnostic chemistry while discounting the same acquisition artefact everywhere it recurs.

## Attempts

### 2026-12-12: Exposure-weighted binary and amplitude residuals

[Retrieval occupancy](../experiments/2026-12-12_discovery_retrieval-occupancy.md) measures each retained coordinate's FIT-only owner prevalence and compressed amplitude mean by observable adduct and depth. Compare an uncentered binary channel, centered binary occurrence and centered compressed amplitude to the two-scale model.

Failure locus: pending

### 2026-12-12: Recipient magnitude remains informative

[41039](../experiments/2026-12-12_discovery_retrieval-occupancy.md) conditional binary .56177 vs binary .56559 and Duplex .60215 on 18,038 supplied TRAIN recipients. Centered amplitude .59792, unchanged fixed joint within uncertainty. No apparent gain from subtracting this expected pattern.

Failure locus: inputs. A retained token's prevalence does not specify the probability that this molecule under this acquisition should have produced that ion. The acquisition regime was also dominated by one cell. Binarization discarded variation that transferred despite lower training loss.
