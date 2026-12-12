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
