---
date: 2026-12-12
line: discovery
arm: deployment-geometry
status: running
result: unknown
topics: inverse, architecture, training-recipe, instrument-shift
code: scripts/discovery/deployment_geometry.py
scratch: data/tmp/discovery_deployment_geometry_20261212/
---

## 2026-12-12 · What differences can the trained weights express?

Records search for 40098, atom pair, weight reading, isotropic and Hadamard found [the 40098 input distinctions](2026-12-12_discovery_branch-mass-contrast.md), [direct versus learned evidence](2026-12-11_discovery_isomer-weights.md), [earlier rank-interaction work](2026-12-11_discovery_scan-weights.md), [trajectory](2026-12-12_discovery_trajectory.md) and [the signed production treatment](2026-12-12_discovery_deployment-inverse.md). [40098](2026-12-12_discovery_branch-mass-contrast.md) found 1,303 of 1,485 close nitrogen-free pairs consist of two long acyclic esters. Median channel Hamming distances 1 / 4 / 50 / 0 substantially privilege atom-pair information.

Read-only aggregate geometry check approved by parent. Rebuild those exact direct comparisons using the 40012 literal bits, 39783 composition and component assignments, 40098 structural groups. No actual B4 scans, proposal labels, scores on the corresponding observations, judgments, new training, external or protected data. This asks how strongly a trained network can respond to a structural difference, never whether the sign is correct on a particular measured owner. Compare the archived 38350, 40125 mixed and 40125 balanced separately.

Directly factor each weighted candidate response into explicit and learned contributions. For each of the 5,105 same-formula structural contrasts (.65 or greater Morgan-2 similarity, distinct components), report candidate-only normalized distance and the standard deviation of each contribution and their sum under two references. The idealized one uses every nonconstant 1,024-coordinate Walsh sign vector and its negative at the *input* of the terminal spectral layer normalization. This exactly spans its nonconstant subspace. It treats each direction symmetrically before learned scale and ignores predictive structure or the frequency of actual queries. As a population sanity check use 2,046 evenly spaced, unlabelled signed FIT sparse measurements across the original 70,902-owner source. These provide the same unrelated background in all treatments. No corresponding label is used and no measurement is paired with either molecule as a target. Center differences across reference directions before computing spread. Any additive prior cancels.

Repeat with the atom-pair channel masked on both structures before the actual candidate encoder. This also affects normalized fingerprint length. Measure N-free long esters versus N-bearing long esters and aromatic controls. Predict the original median contrast amplitude for N-free long esters is below 70% of N-bearing aromatic at the unrelated FIT background. Predict atom-pair erasure reduces it by ≥40% with <25% reduction on the latter. Expect mixed to expand the N-free long ester amplitude by ≥15% and balanced by ≥10% again. Real-query span could reverse a conclusion from synthetic directions. Even an increased span may simply reflect a less useful broad response or memorization. No estimate of evidence correctness or transfer follows from this diagnostic alone.

### Cost

Fixtures 1 CPU, 3 GiB 35s, .002 CPU-h/.65 GiB anonymous expected against import budget .001 CPU-h/.5 GiB. Real path CPU only. Use cached direct graphs and an exact sparse first linear transform, no new structure values. One loaded model at a time. Evaluate each distinct candidate once per intervention, then one sparse projection of the complete difference matrix and one learned matrix product for each background. Avoid 5,105 × 9,216 × 2,046 × 12 dense explicit contractions. Estimate .015–.040 CPU-h on 4 CPUs, 4.5 GiB peak RSS/2.4 anonymous, vs ~.008 CPU-h and 2.7 GiB RSS/1.4 anonymous for 1.2 GB signed weights, 40012 assignment authentication, ~100 GFLOP of query blocks, ~350 GFLOP of explicit and learned contrast blocks after sparsification, and final reductions. Cap 7 GiB, 89s. Keep only aggregate contrasts.
