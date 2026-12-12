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

### 2026-12-11: Nested conditional V5 density

[37789](../experiments/2026-12-11_discovery_origin-density.md) preserved the original prices to 4.44e−15 log units. On 839 held-library development owners N−P against Direct was −.00028 [−.00274,+.00219]. Raw N as a secondary control gained .01705 on masked and .06213 on writer-only owners but lost .00170 on members, with uncertain exact effect. Using catalogue/generated categories gave 66 informative generated positives for the Enveda-held fit. Dividing by nomination source left three writer-only positives and exposed catalogue keys to generated competitors within shared categories. That latter raw N control lost .02520 exact.

Failure locus: inputs. The primary spelling likelihood ratio was weak within sources. Raw likelihood retains a discovery signal in the catalogue/generated partition. Whether its membership cost can be controlled independently remains open.

### 2026-12-11: Frozen attribution of catalogue losses

[37803](../experiments/2026-12-11_discovery_origin-density.md) kept catalogue logits fixed and updated only generated ones. On 839 development owners held by library, the masked change was +.01665, member −.00167, exact +.00108 [−.00152,+.00363]. All 11 member harms came from generated challengers to unchanged catalogue targets. Keeping origin mass fixed still permits changes to the strength of individual challengers.

Failure locus: objective. Conditional log loss alone offers no guarantee on the paid positions of competitors whose own scores are fixed.
