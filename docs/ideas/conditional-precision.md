---
idea: conditional-precision
title: Separate physical confidence across formulas and within each formula
status: open
since: 2026-12-12
pitch: Learn what a spectrum resolves about each layer of structural identity by measuring the stability of its reaction evidence on actual alternatives.
topics: inverse, architecture, forward-model
---

# Separate physical confidence across formulas and within each formula

## Claim

A spectrum can settle an exact inventory without locating its substitutions. It can also identify an arrangement reliably under a given inventory while leaving competing adduct hypotheses unresolved. Model those questions at their natural scales. Estimate uncertainty from the measured acquisition, the number and type of genuinely independent ions, and how each reaction's evidential value changes under uncertainty about its rate, calibration and orientation. Measure stability across chemically different alternatives and across isomers separately. One reliable ion that distinguishes a unique topology should affect the choice even if most ions occur in the entire series. A repeated detector artefact should carry very little weight no matter how many reactions could explain it.

Apply learned reliability to the change in log probability caused by physical evidence. Preserve the total hypothesis mass when the data do not distinguish alternatives and preserve earlier preferences when the later measurement is uninformative. Learn the upstream assignments, absolute process intensity, exposure reliability and conditional inference together from complete physical competitions. The same description extends from precursor and inventory to localized substitutions, missing reaction paths and structures proposed during inference.

## Attempts

### 2026-12-12: Conditional physical precision

[Conditional precision](../experiments/2026-12-12_discovery_conditional-precision.md) tests separate learned powers of the integrated formula likelihood ratio and the conditional structural likelihood ratio, using scan support and sensitivity to uncertain activity.

Failure locus: pending

### 2026-12-12: Separate powers under transferred offsets

[40315/16](../experiments/2026-12-12_discovery_conditional-precision.md) produced opposite deviations of the two powers in 488/519 historical and 1095/1233 prospective retained groups. Stronger structure and weaker formula updates learned on FIT face the opposite local gradients in both raw populations. Products .50344/.72449 vs .50624/.72286, neither difference resolved.

Failure locus: objective. Training held the transferred native and prior terms fixed. The physical update can mask errors in those offsets on FIT and reproduce them elsewhere. The supplied transfer gain over exchange does not establish the right allocation of evidence under a different prior and set of competing structures.
