---
idea: cooperative-cleavage
title: Predict joint fragmentation propensities of chemically linked sites
status: open
since: 2026-12-12
pitch: Predict whether one broken bond enables a second cleavage, across every possible path in the graph and the ions left unobserved.
---

# Predict joint fragmentation propensities of chemically linked sites

## Claim

Writing the response of a pair as a product of single-site rates prevents the model from preferring the pair A,B and the pair C,D while rejecting the crossed alternatives A,D and C,B. The identity and chemical context of both cuts can change which joint product is likely, even when all four sites would cleave readily alone. Model initiating and terminating chemistry, how their interaction varies along the intervening segment, and the competition between the central product and charge retained on either side. The same response determines the rate for an observed path and the missing probability for paths that produced no observed ion. Integrate over all paths, including paths inconsistent with every measured mass. Use directed graph propagation and conditional path interaction to make attachment isomers distinguishable whenever their fragmentation differs.

## Attempts

### 2026-12-12: Complementary low-rank propensities

[Joint propensity](../experiments/2026-12-12_discovery_cooperative-cleavage.md) weights the bridge and ring pair opportunities with latent complementary softmax roles. One segmented sum computes the exact integral per drawing for all pairs without a quadratic table. Compare independently fitted separable, like-role, complementary and mark-only readers.

Failure locus: pending

### 2026-12-12: Distances transfer, complementary roles uncertain

[40205](../experiments/2026-12-12_discovery_cooperative-cleavage.md) sees the largest gain from local geometry, including on identical typed ion support. Directed complementary roles reduce the FIT loss and help on the supplied receiver, with no evidence for an ordering improvement on matched-coverage pairs. Tied roles remain competitive. The roles see only the endpoints for total opportunity, while the observed marks also see the intervening segment. A path-conditioned integral could resolve this asymmetry.

Failure locus: unexplained
