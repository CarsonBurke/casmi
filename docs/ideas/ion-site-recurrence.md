---
idea: ion-site-recurrence
title: Let assigned ions update the molecular sites that explain other ions
status: open
since: 2026-12-12
pitch: Learn a molecular explanation jointly over all ions by letting their provisional assignments update sites and send evidence back to the peaks.
---

# Let assigned ions update the molecular sites that explain other ions

## Claim

A peak can be locally consistent with either of two molecules. Its interpretation depends on the other peaks attributed to the same reaction centre, on adjacent atoms and on changes of the same fragment across scans. Infer assignments, deposit learned ion messages at sites according to the assignments, update the chemical state, and use that state to reassign each peak. Repeat to reconcile the peak set with a shared fragmentation history. Learn which assignments corroborate each other and which compete for the same observed signal. The same representation can identify the missing neighbourhood of a proposed partial structure from what remains unexplained.

## Attempts

### 2026-12-12: One round of weighted ion feedback

[atom-recurrence](../experiments/2026-12-12_discovery_atom-recurrence.md) routes a learned message to each atom via the posterior over sites under each physical head. The updated keys can change every other ion's assignment.

Failure locus: pending.

### 2026-12-12: Single feedback results

[41445/62](../experiments/2026-12-12_discovery_atom-recurrence.md) .75182 internal, .58167 prospective vs .55732 for separately trained K1. Averaging feedback across sites costs .06088 prospective.

Failure locus: comparison. The reader uses site information but the intervention leaves within-ion nonlinearities and between-ion updates entangled. W1 competition remains weak.
