---
idea: recurring-weak-ions
title: Retain repeatable weak product ions and separate their acquisition dependence
status: open
since: 2026-12-12
pitch: Preserve faint product ions and losses whose recurrence or dependence on the acquisition distinguishes nearby molecular structures.
---

# Retain repeatable weak product ions and separate their acquisition dependence

## Claim

A pooled intensity ranks weak but repeatable evidence behind one strong ion. Retain the evidence of individual scans, coalesce ions at physical resolution and infer how the appearance of a fragment changes across energies and adducts. Distinguish reproducible signals and real acquisition effects from random abundance variation. Give the structural energy model access to those distinctions at every comparison.

## Attempts

### 2026-12-12: Measured recurrence and conditional contrasts

[Signed projection](../experiments/2026-12-12_discovery_recurrence-spectra.md) retains the original signal and adds held-out scan support and signed condition contrasts.

Failure locus: pending. This sparse approximation tests structural retrieval under a bounded input representation.

### 2026-12-12: Direct physical audit

[38348](../experiments/2026-12-12_discovery_recurrence-spectra.md) verified 92.84% recovery for repeated coordinates previously missing after pooling, 54.88% for coordinates seen on at least one half and exact preservation of 48,222,498 original terms.

Failure locus: inputs. The 880-token row still drops 1,951 recurrent fine coordinates on FIT and the observed contrast is restricted to a nominal grid. Recovery by itself says nothing about the model's ability to resolve competing structures.
