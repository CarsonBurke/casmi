---
idea: cluster-circuit
title: Propagate fragment masses over every cyclic connectivity state
status: open
since: 2026-12-12
pitch: Resolve each molecular cycle exactly by summing connected marked components on a graph decomposition with small separators.
---

# Propagate fragment masses over every cyclic connectivity state

## Claim

The charged fragment is the single marked connected component in a randomly thinned molecular graph. At a graph separator, distinguish atoms outside the fragment from the partition of the remaining atoms by connectivity through the processed subgraph. Sum all internal outcomes inducing the same state. The number of live separator atoms limits computation even when the molecule contains many rings. This recovers normalized probabilities of ions formed by arbitrary cuts, allows hydrogen exchange only across their real boundaries, and resolves alternate channels around rings that destroy the physical meaning of apparent bridge cuts. Differentiate the circuit so bond retention, boundary reactions and charge origin learn from every observed ion.

## Attempts
