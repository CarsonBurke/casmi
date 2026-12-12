---
idea: ion-endpoint-attention
title: Condition molecular attention on where a measured fragment can end
status: building
since: 2026-12-12
pitch: Tie the evidence of each ion to local features at the two ends of every break compatible with its exact measured mass and complementary loss.
---

# Condition molecular attention on where a measured fragment can end

## Claim

A spectrum can establish that a part of a molecule is present without identifying which attachment site bears it. Treat every mass-compatible cleavage as a latent assignment. Let the measured ion query the actual atoms on both sides of that break, conditioned on the scan, the surrounding graph and the competing explanations of other ions. Combine feasible assignments with a fallback for unmodelled fragmentation. The correct structure should explain the peaks with high probability at chemically consistent sites even if rival isomers present the same list of achievable fragment masses. Sharing these site keys between discrimination and molecular completion provides a way to localize the changes a failed candidate needs.

## Attempts

### 2026-12-12: Anchor ion attention with directed bridge mass witnesses

[Endpoint](../experiments/2026-12-12_discovery_atom-endpoint.md) adds mass agreement to the atom potentials before normalizing over sites. Exchange endpoint identity while preserving mass matches to test the joint assignment.

Failure locus: pending.

### 2026-12-12: Fixed production fit

[Grounded](../experiments/2026-12-12_discovery_atom-grounded.md) extends the endpoint comparisons to every permitted supplemental owner, including the retrieval misses.

Failure locus: pending.

### 2026-12-12: Physical assignment affects discrimination

[41401](../experiments/2026-12-12_discovery_atom-endpoint.md) keeping counts but decoupling the assigned sites cost .02651/.02676/.01594 historical, prospective and W1. Simultaneous intervals all positive. No resolved advantage of intact over the interventions after adding to a stronger reader.

Failure locus: comparison. The standalone gain need not be incremental to another reader trained on the same physical constraints.

### 2026-12-12: Retain only the site association

[Residual](../experiments/2026-12-12_discovery_endpoint-residual.md) asks whether the excess over the count control carries new information after the existing reader.

Failure locus: pending.

### 2026-12-12: Assign ions at two graph boundaries

[Segment](../experiments/2026-12-12_discovery_atom-segment.md) extends localization to retained components between two breaks, including the two complementary products of ring opening.

Failure locus: pending.

### 2026-12-12: Isolate location on literal H1 and NP500 competitors

[41415–16](../experiments/2026-12-12_discovery_atom-literal-endpoint.md) grounded .25 intact minus count changes H1 +.00626 and NP500 −.00005 at preserved source and formula mass. Fixed positions yield +.00099 and zero. Among 478 NP500 listed hits, 41394 intact over count +.02618 [.00016,.05219] standalone.

Failure locus: comparison and transfer. A gain in the restricted member comparison did not identify a reliable addition to the much stronger v13 policy. Most of the H1 point gain depends on allowing offers to cross source or formula positions.

### 2026-12-12: Stronger fit and isolated evidence

[41400](../experiments/2026-12-12_discovery_atom-grounded.md) prospective .60323 and .02961 ahead of count. [41402/14](../experiments/2026-12-12_discovery_endpoint-residual.md) count-subtracted score applied to v13 changes W1 by +.00071 and +.00007.

Failure locus: comparison. Additional ranking value on the exposed incumbent. Evidence for localization survives the larger training set but neither direct addition nor differencing against the randomized assignment expectation improves W1 reliably.

### 2026-12-12: Separate new fragment incidence from counts

[41448/58](../experiments/2026-12-12_discovery_atom-segment.md) prospective .02696 above separately trained K1 and .01656 above K2 count-only with exact K1 assignments. Ring removal costs .04264.

Failure locus: comparison. Better raw prospective scores and sensitivity to the correct physical location do not yet predict gains on v13 competitors.
