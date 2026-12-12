---
idea: external-isomer-prior
title: Condition an inverse on independent evidence for structural changes at rare ions
status: open
since: 2026-12-12
pitch: Learn the meaning of a peak or loss through independent measured molecules whose exact-composition competition identifies a structural difference, with acquisition-aware evidence transport.
topics: architecture, training-recipe
---

# Condition an inverse on independent evidence for structural changes at rare ions

## Claim

Use all independent measured structures to teach one spectrum encoder the difference between molecules that share a formula. A rare peak can matter enormously to a natural product and receive almost no gradient from a synthetics-heavy learning distribution. Another laboratory may have measured that ion on a different chemistry. Estimate what changes when it appears, matching alternative products and parent masses within a source wherever possible. Transfer those structural contrasts into the inverse through continuous mass, ionization, collision-energy and local graph context. Let a measured occurrence on independent chemistry inform a candidate even if its absolute m/z has rarely been seen in the primary fit. Retain physical stoichiometry, directionality and source coverage to distinguish the absence of a fragment from the absence of independent support. Generalize this to paired fragment and neutral-loss paths, learning which structural changes have transportable evidence and which need instrument-specific conditioning.

## Attempts

### 2026-12-12: strictly independent measured coverage

[External isomer prior](../experiments/2026-12-12_discovery_external-isomer-prior.md) first identifies measured opportunities beyond the complete corpus in the registered open library. It measures whether the intervention can reach the rare observations and same-composition competitors, retaining every old evaluation exclusion.

Failure locus: pending

### 2026-12-12: External independent projection measured

[39114 and 39126](../experiments/2026-12-12_discovery_external-isomer-prior.md) issued 247 independent supplementary structures. Six of 38 raw development NP owners gain an unseen bin, none of 670 E180. The 23 supplementary observations with a same-composition peer change zero rare or unseen support thresholds on all cohorts.

Failure locus: data. Admissible high-resolution paired labels outside the observed chemistry are too sparse for the projected compositional contrast. Other objectives including uncertain labels remain open.

### 2026-12-12: Price the larger open population

[Nitrogen coverage](../experiments/2026-12-12_discovery_nitrogen-coverage.md) isolates the public measurement, ambiguity and assignment losses and prices additional independently measured sources under a single identity rule.

Failure locus: pending
