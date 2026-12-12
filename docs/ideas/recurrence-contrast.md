---
idea: recurrence-contrast
title: Use the neighboring mass windows to normalize evidence for recurrent fragments
status: open
since: 2026-12-12
pitch: Recover the ion identities discarded before assignment by measuring each coherent cross-scan trajectory against the alternative explanations available just above and below its observed mass.
---

# Use the neighboring mass windows to normalize evidence for recurrent fragments

## Claim

A structurally informative ion can be below the intensity cutoff in every scan. A true fragment follows the same carrier, polarity and collision-energy trajectory across acquisitions, with residuals consistent with the precursor. A molecule with many eligible subgraphs can also explain an arbitrary nearby mass. Condition the likelihood on all the opportunities nearby. Let alternative directed paths explain one measurement jointly, let recurrence strengthen a path only to the extent that the acquisition settings make it surprising, and use chemistry shared with the stronger identified products. Do this for the complete observed spectrum, including internal steps and products beyond two cuts. An extra measurement with indistinguishable opportunities at all nearby masses should change no molecular score.

## Attempts

### 2026-12-12: Three-way location likelihood

[Observed recurrent evidence](../experiments/2026-12-12_discovery_recurrence-contrast.md) connects 18 million previously excluded recurrent components to the same directed bond states as the retained products. Compare unnormalized and conditional evidence, with and without support and shared chemistry.

Failure locus: pending

### 2026-12-12: Held acquisitions and a rounding artifact

[40362](../experiments/2026-12-12_discovery_recurrence-contrast.md) measured an overall tie vs the retained-only quality model. Dense cases gain ~.007 vs erasing the new path. The three windows have a tick-grid cue. Each fitted rate depends on chemical states learned from the strong ions. Its rate does not see which route the model inferred for a particular retained ion in this acquisition.

Failure locus: inputs
