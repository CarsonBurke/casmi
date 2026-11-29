---
idea: acquisition-replicated-rival-veto
title: Validate candidate-specific fragment evidence across acquisitions
status: open
since: 2026-11-28
pitch: Use acquisition-validated candidate-specific fragment evidence to revise prior odds across the entire shelf
---

# Validate candidate-specific fragment evidence across acquisitions

## Claim

Infer the structure whose predicted fragment trajectories jointly explain the measured acquisitions. Learn what qualifies as independent evidence under a change in energy, adduct or instrument. Compare competing fragment assignments on the peaks they disagree about, including predicted peaks that should have been observable. Accumulate evidence against every rival and let provenance set the odds where acquisitions cannot distinguish them.

## Attempts

### 2026-11-28: archived same-formula reader agreement

The static top-five Forward-v2 and Omni consensus switch loses .02632
[−.03894, −.01876] on the signed W1 class mix and .03582 [−.06559, −.00981]
on H1. It demotes more correct winners than it rescues. The existing
scalar agreement cannot serve as an acquisition-level veto.
[Record](../experiments/2026-11-28_ideate-order_shelf-audit.md)

Failure locus: inputs

### 2026-11-28: frozen peak support across recorded cells

The exact v2 peak tape supports a same-formula top-two test across two
recorded cells on 1,129 W1 queries. One rescue and 15 demotions give
−.00347 [−.00445,−.00112]. The adjusted perfection ceiling is
+.0175–.0186 if the hidden absent queries contribute zero transfer.
The H1 archive has no cross-cell comparisons. AUROC over top-two pairs
containing truth is .486 W1 and .523 H1 for mean exclusive peak
support. The broader claim requires calibrated intensity or
absent-emission evidence.
[Record](../experiments/2026-11-28_ideate-order_shelf-audit.md#2026-11-28-attack-result)

Failure locus: inputs

### 2026-11-28: retain only shared-ion relative intensity

A normalized shape contrast at shared occupied peaks improves
W1 directional AUROC over uniform and rotated weights, at
.596 vs .563/.554. It fails that control on H1. Fixed native
swaps lose −.03576 W1 and −.03571 H1.
[Record](../experiments/2026-11-28_ideate-order_common-intensity-decision.md)

Failure locus: inputs

### 2026-11-28: condition shape on incumbent uncertainty

Restricting the archived measured-shape rule to the lowest native
score-gap quartile removes the large W1 loss and gives +.00120
[−.00191,+.00459]. The stricter control-excess rule gives +.00028
[−.00075,+.00061]. Its gross upper endpoint is +.00112.
[Record](../experiments/2026-11-28_ideate-order_uncertainty-shape-gate.md)

Failure locus: inputs
