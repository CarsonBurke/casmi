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

### 2026-12-12: Additional source inventory measured

[39308](../experiments/2026-12-12_discovery_nitrogen-coverage.md) finds 71 new nitrogen-free keys before full custody, versus 11,781 in the earlier B4 aggregate and 326 in current FIT.

Failure locus: data. The largest measured opportunity exists in the covered corpus and weakly labelled suffix, with independent deployment authority still required.

### 2026-12-12: Separate deployment capacity

[Deployment measurements](../experiments/2026-12-12_discovery_deployment-measurements.md) asks how many independent measured donors remain after identity, acquisition and control custody for a separate deployment-only estimator. This keeps the strict discovery comparison unchanged.

Failure locus: pending

### 2026-12-12: Deployment-only measured expansion

[39714 and 39783](../experiments/2026-12-12_discovery_deployment-measurements.md) issued 70,662 additional neutral identities on 383,119 scans after recording, physical alias, opposite-polarity and source review. Among 2,614 oxygen-rich N-free owners, 1,540 have peers under that composition. This permits independent production-only likelihood fitting. It provides no score evidence yet.

Failure locus: pending
