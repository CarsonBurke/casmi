---
idea: conditional-trace
title: Recover the ion evidence that earlier scoring stages have left unused
status: open
since: 2026-12-12
pitch: Infer marginal information from trace ions after conditioning on a complete high-signal assignment, with an uncertainty budget for redundant measurements.
---

# Recover the ion evidence that earlier scoring stages have left unused

## Claim

Represent the posterior as the distribution induced by the strongest observations followed by the precise change due to the remaining evidence. A weak ion can identify one attachment on a shared scaffold. Its entire value is the evidence left after the common structures explain the prominent ions. Infer that difference while holding the graph, acquisition and other measured peaks fixed. Extend the conditioning across collision energies, repeated scans, reaction paths and evidence already counted by retrieval. Calibrate the increment with matched rank competitors and source-specific background ions.

## Attempts

### 2026-12-12: Intervention by abundance

[41652](../experiments/2026-12-12_discovery_atom-weak.md) found five small positive point effects using conditional weak evidence, vs three losses using strong. [Atom trace](../experiments/2026-12-12_discovery_atom-trace.md) checks other thresholds and training distributions.

Failure locus: pending.

### 2026-12-12: Calibrate both information sets

[Atom censor](../experiments/2026-12-12_discovery_atom-censor.md) randomizes availability of physical support for weak ions at training.

Failure locus: pending.
