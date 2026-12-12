---
date: 2026-12-12
line: discovery
arm: deployment-geometry
status: completed
result: "40195. 1,303 long N-free ester pairs, unrelated FIT median response spread .686→2.379 mixed→2.293 balanced. Mixed without atom-pair inputs .752. No corresponding spectra or outcome measurements."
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

## 2026-12-12 · Strong channel response to the training mixture

40180 passed all three fixtures including exact sparse versus direct width and rank-8 Walsh span, .49 GiB anonymous. [40195 summary](../../data/tmp/discovery_deployment_geometry_20261212/summary.json) `4c39316fa1e4f6ca0c6faaffd6f33f24c802ad89d874e5a81a826124231cb086`, 5,881 distinct structures, 5,105 contrasts. 25.66 CPU-s, 1.895 GiB peak RSS, 1.106 GiB sampled anonymous. 16 actual candidate encodings per model and treatment reproduced the dense encoder within 2e-6 absolute plus 1e-4 relative.

Medians of per-pair response standard deviation over the unrelated observations. Each row summarizes three independently trained models. AP refers to the 2,048 atom-pair coordinates.

|Direct contrast|Pairs|Compositions|38350|Mixed|Balanced|38350 w/o AP|Mixed w/o AP|Balanced w/o AP|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|N-free long acyclic esters|1,303|303|.686|2.379|2.293|.355|.752|.883|
|N-free others|182|84|.883|1.805|1.627|.721|1.127|1.022|
|N-free aromatics|45|29|1.200|1.346|1.322|1.230|1.390|1.318|
|N-bearing long acyclic esters|668|142|.844|2.119|2.074|.869|1.166|1.195|
|N-bearing aromatics|1,907|1,325|1.434|1.596|1.579|1.387|1.505|1.458|

N-free aromatic is a subset of others. Long acyclic ester means ≥16 C with a C(=O)-O-C motif, including some related chemical groups. The largest composition contributes 4.1% of N-free long ester pairs. Giving each composition equal weight gives means .794, 2.258 and 2.206. N-bearing aromatics show only 1.459, 1.602 and 1.589 under this weighting.

Normalized learned distance on N-free long esters increases .369→1.254, against an unchanged explicit distance .406. Median explicit response rises .147→.156, learned .640→2.321. Masking AP before either encoder lowers the mixed median by 68.4% among N-free long esters, 5.7% among N-bearing aromatics. Both representations renormalize after masking. This attributes the sensitivity to the presence of AP, without identifying any individual bit or excluding important interactions. The much larger response after direct training could partly reflect memorization.

The idealized terminal probes found .588→2.089→2.261 on N-free long esters. Their +8.2% final increment reverses to −3.6% under unrelated FIT occupancy. The forecast of an additional ≥10% amplification fails both. The geometry is specific to candidate distinctions and directions available to the scorer. Correct predictive signals, calibration, performance on new molecular identities and transfer to raw acquisitions remain separate questions.
