---
idea: ion-transport
title: Preserve the joint ion likelihood under measured mass calibration shifts
status: open
since: 2026-12-12
pitch: Learn an uncertainty-aware continuous inverse whose local sensitivity is small across replicate measurement variation and large at composition-changing mass differences.
---

# Preserve the joint ion likelihood under measured mass calibration shifts

## Claim

A high-resolution ion token should encode which peak, neutral loss, parent and acquisition were measured together. Infer a distribution over true masses from replicated acquisitions with independent calibration anchors. Carry each peak's mass, complementary loss and their correlated errors jointly into the molecular score. Learn the embedding geometry from same-ion replicates and composition-changing alternatives so that transfer across instruments survives without blurring separately resolvable chemistry. Query and drawing can refine their alignments against the unresolved peaks. Marginalize ambiguous assignments before committing to an identity.

## Attempts

### 2026-12-12: Audit the local geometry of two learned first projections

[Ion transfer](../experiments/2026-12-12_discovery_ion-transfer.md) measures the separation of physical repeats and controlled nearby alternatives before downstream nonlinearities.

Failure locus: pending

### 2026-12-12: Hard partitions preserve small distinctions and disrupt acquisition transfer

[38457 and 38469](../experiments/2026-12-12_discovery_ion-transfer.md) found 9.48× the original angular penalty over likely same-ion acquisition pairs after reallocating the fragment bins. The fine partition separated 99.09% of the deliberately shifted power. Even exact continuous fragment and neutral-loss marginals cannot distinguish the three-precursor construction, because the per-peak relation was removed. A joint, uncertainty-aware ion representation remains untested.

Failure locus: inputs
