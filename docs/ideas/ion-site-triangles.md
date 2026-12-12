---
idea: ion-site-triangles
title: Infer a reaction network by closing triangles across atoms and observed ions
status: open
since: 2026-12-12
pitch: A molecular bond and two ion assignments form a testable relation that neither assignment carries in isolation. Infer the connected reaction geometry jointly with molecular identity.
---

# Infer a reaction network by closing triangles across atoms and observed ions

## Claim

Maintain a directed relation for every pair of sites, informed by covalent structure, reachable products and loss assignments. Sites that repeatedly explain the same ion should sit in the right chemical relation. Each molecule predicts which endpoints can jointly explain an ion, and the measurement predicts which atom pairs are active. Exchange the messages in both directions and update through shared third sites to reconstruct a hidden reaction network. Learn to assign correlated measurements jointly while permitting independent ion production in the same scan. A residual pattern of incompatible relationships indicates where to rewrite a failed structure.

## Attempts

### 2026-12-12: Conditional site and peak update

[Atom triangle](../experiments/2026-12-12_discovery_atom-triangle.md) forms joint assignment statistics between pairs of atoms through their shared observed peaks. Read each peak back through covalent and learned interaction matrices.

Failure locus: pending.

### 2026-12-12: Substituting independent marginals

[41628](../experiments/2026-12-12_discovery_atom-triangle.md) marginal substitution changes aggregate RR by ≤.000058 across five prior additions, complete removal by ≤.00067.

Failure locus: implementation. The single message passes through a normalized transition and a second small assignment multiplier before affecting the logits. Direct joint-path supervision and recurrent pair updates remain untested.
