---
idea: assembly-competition
title: Learn support across heterogeneous assemblies from matched molecular competitors
status: open
since: 2026-12-11
pitch: Use supervised competition among mass-compatible measured structures to learn a common spectral likelihood over any combination of generated products.
topics: generation, neural-ranker, forward-model
---

# Learn support across heterogeneous assemblies from matched molecular competitors

## Claim

Different writers propose alternative explanations of one observation. Their private scores need not share a scale. Reduce all routes to the molecular graphs they imply. Score each graph's predictions of measured fragment and loss channels with a common likelihood learned on matched structural competitors, integrating the probabilities of physically equivalent assignments. Exploit the competition among graphs for each measured peak, including the missing high-probability ions. Separate probability mass supplied by the proposal process from evidence in the acquisition. This allows a strong assembly interpretation from any route to outrank weaker competitors from all the other routes, including when every proposed graph is absent from training.

## Attempts

### 2026-12-11: Source-specific likelihood from measured isomer competitions

[Assembly rank](../experiments/2026-12-11_discovery_assembly-rank.md) fit 32 projected models on authorized measured owner pairs from disjoint sources. On 739 previously studied questions, graph consensus plus half the measured conditional log odds gave .045070 RR at 25, +.011417 [.005291,.018355] over spelling votes and +.009802 [.004174,.016078] over graph consensus. The model alone gave .019009. Across two intensity treatments the change in gain was +.008546 [.002193,.015391]. 84 of 100 reachable logged identities were retrieved. The dominant effect was moving already reachable answers earlier.

Failure locus: support and calibration. Physical competition alone does not preserve high-confidence assembly priors. Of 655 misses, 639 were absent from all inputs. A learned conditional discriminator within an observed formula has no training signal for how much prior mass an entirely different graph class or parent formula deserves.
