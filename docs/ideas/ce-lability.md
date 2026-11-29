---
idea: ce-lability
title: Collision-energy lability as evidence
status: open
since: 2026-11-23
pitch: how a structure's fragments break down across collision energies discriminates it from same-formula rivals
topics: forward-model
---

# Collision-energy lability as evidence

## Claim

Fragmentation is kinetic: as collision energy rises, a precursor's fragments appear, grow and are consumed in turn,
in an order set by bond energies and rearrangement barriers. Two same-formula rivals can share a fragment set at one
energy and still differ in how it breaks down across energies: which fragment saturates first, where the precursor
vanishes. A bag holding scans at several energies (or a stepped energy) carries that breakdown curve. A model that
predicts the curve from structure discriminates rivals that every single-energy reader leaves tied.

See also `latent-collision-energy` (the scan's effective energy, inferred rather than read from metadata).

## Attempts

### 2026-11-11: fragment-kinetics E1/E2

Truth .996 against rival .995. The P4 lability model was culled, and the omni-s kinetics gate was reverted (cited
by the 2026-11-23 red team, [record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md)).
The read used metadata energies, which are unreliable across instruments and protocols (see
`latent-collision-energy`), and a lability model on hand features rather than a learned breakdown curve.

Failure locus: inputs

### 2026-11-28: within-condition ordinal activation check

On the widest matched scalar CE contrast per owner, fractional
neutral-loss depth orders the endpoints .979 W1 (679) and .945
NP500 (145), ahead of raw precursor survival (.904/.845).
H1 supplies no CE labels. The proxy verifies part of the
acquisition geometry. Candidate-specific response is untested.
[Record](../experiments/2026-11-28_ideate-order_ordinal-activation.md)

Failure locus: none

### 2026-11-28: predict common-product turnover at two exact endpoints

W1 frozen Forward-v2 turnover margin yields .615 directional
AUROC versus .483 after observed product order rotation. The
native top-two swap loses −.00174 [−.00256,−.00056], with no
rescues. The rank-two oracle on measured support is +.00430.
[Record](../experiments/2026-11-28_ideate-order_kinetic-turnover.md)

Failure locus: inputs

### 2026-11-28: widen the fixed trajectory challenger to ten

Matched throughput covers 33 reachable truth challengers and
+.01348 oracle on W1. The measured widest-margin policy loses
−.00862 [−.01160,−.00564] with one rescue and 36 harms.
The measured trajectory is more specific than rotation and
still too weak for this decision.
[Record](../experiments/2026-11-28_ideate-order_kinetic-wide-challenge.md)

Failure locus: inputs
