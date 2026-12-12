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

Failure locus: inputs. The limiting inputs were the supplied lists and uncalibrated priors from the individual proposal generators.

Failure locus: support and calibration. Physical competition alone does not preserve high-confidence assembly priors. Of 655 misses, 639 were absent from all inputs. A learned conditional discriminator within an observed formula has no training signal for how much prior mass an entirely different graph class or parent formula deserves.

### 2026-12-11: Connector proposals at fixed evidence strength

[37250](../experiments/2026-12-11_discovery_assembly-rank-extension.md) raised logged availability to 108 cases with a separate intervening-connector ballot. Seven of eight newly visible identities survived, but 12 established successes were displaced and rank loss among shared hits cost .004124 RR. Net −.003664 [−.008256,.000780] vs four lists. Splitting the mixed-channel prior gave −.002276 [−.006220,.001867].

Failure locus: training-signal. The equal 2/rank assumption for a new source allocates it high mass irrespective of its conditional support. A likelihood trained only within measured isomer sets cannot estimate the prior for the new route.

### 2026-12-11: Deeper nominations preserving all earlier odds

[37358](../experiments/2026-12-11_discovery_assembly-rank-deep.md) priced novel distal graphs at ranks 26 through 128 and preserved all prior terms. Availability 100→131 yielded 80 hits instead of 84 and −.000220 [−.000518,+.000055] RR. Only one newly available natural absence survived the cutoff. Five previous successes fell below it.

Failure locus: training-signal. High confidence on a measured isomer challenge does not imply the correct graph is preferred among hundreds of generated alternatives selected by their own fragmentation scores. Deeper nomination by itself provides no calibrated likelihood ratio for the earlier versus later graphs.
