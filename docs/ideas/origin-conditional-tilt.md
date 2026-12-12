---
idea: origin-conditional-tilt
title: Use new likelihood evidence to refine molecular choices within each origin
status: open
since: 2026-12-11
pitch: Learn which molecule explains the observed evidence among known or newly written alternatives even where examples cannot teach how often each origin should win.
topics: generation, neural-ranker, writer
---

# Use new likelihood evidence to refine molecular choices within each origin

## Claim

Conditional choices can transfer across instruments, collections and candidate generators even when discovery rates shift radically. A likelihood gap that identifies the better of two novel structures need not tell us how much probability to reserve for all unknown chemistry. Give an existing scorer's assignment of that probability an explicit place in the model. Use it as a constraint while updating how each structure explains the evidence inside its own group. Share transferable measurements of likelihood quality across origins. Let enough observed contests teach origin-specific deviations. Keep every unscorable candidate and the outside alternative at their assigned probability. Ultimately use this factorization for multiple evidence streams, learning when each changes odds between groups and how much of its discriminatory power survives after conditioning on group membership.

## Attempts

### 2026-12-11: Conditional update under synthetic prior shift

[37759](../experiments/2026-12-11_discovery_origin-tilt.md) verifies conditional likelihood gradients, partial pooling, probability preservation including unsupported slots and the outside option, and a numerical counterexample where joint pricing flips a writer slope under an irrelevant constant shift. The conditional model preserves the original group probability and remains invariant to the shift.

Failure locus: comparison. Fabricated shifts validate the mechanism only.
