---
date: 2026-12-12
line: discovery
arm: exchange-read
status: completed
result: "38329 TRAIN 169 matched pairs. Exchange changes both feature signs +.00615 [.00234,.00996], BCE −.00824 [−.01119,−.00530]. Explicit double wins 33→38 and native 49→51. All intervals simultaneous across arms."
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: scripts/discovery/exchange_roster.py, scripts/discovery/exchange_read.py, tests/test_discovery_exchange_read.py
scratch: data/tmp/discovery_exchange_read_20261212/
---

## 2026-12-12 · Can the model tell which structural change the spectrum supports?

[38151](2026-12-11_discovery_isomer-weights.md) assigned matched pairs better than it solved both choices. Global centering was insufficient. [38072](2026-12-11_discovery_isomer-mechanism.md) apportioned margins, while [the new objective](2026-12-12_discovery_exchange-loss.md) trains the structural feature signs individually. Prior search on conditional feature exchange found no matching held bit-level assay.

Test the four treatments, joint training and paired control separately. No averaging between fitted models. Use the identical [438 close measured catalogue pairs and 169 matched pairs](2026-12-11_discovery_isomer-exchange.md). Administrative stage derives only the distinct physical addresses of each endpoint population in independently sorted axes. Neither spectrum pairs nor correspondence reach the GPU script. Verify all neural ancestry, one held projection per model per distinct spectrum and one per drawing. No changes to the original grade or fit, no teacher access beyond existing signed models. Compare against the actual issued FP32 margins per arm. No inference beyond conditional TRAIN.

For each pair's changed bits, orient margins positive when each measured target gets the correct sign. Use single-query evidence logits before global fit prior. Report the fraction assigning the two states correctly after additive preferences cancel, the fraction with both signs right, average paired feature BCE, and excess cost relative to a centered score at the same interaction. Pairs have equal weight. Also compare both decisions under explicit normalized bit score alone, learned residual alone and complete score, along with gains and losses between explicit and complete. Keep an unambiguous zero convention for any pair that has no changing bits and count such pairs. Intervals via the same connected family components, paired and simultaneous over all five changes within a metric, conditional on weights. Primary read exchange vs paired control on 169 matched. Predict +.030 on independent signs, +.005 on raw assignments and −.060 nats on BCE. Predict +.025 on both explicit decisions and +.035 on both native decisions. If signs improve without full performance improvement, distinguish lost evidence at pooling or normalization from disagreement with the residual. Treat disagreement as a description, not a causal ablation.

**Budget.** CPU administrative role via cpujob 2 CPUs 4G 33s forecast 2–8 CPU-s .0023 CPU-h, 1.5 GiB RSS vs 1.8s and .6 GiB imports plus signed checks. Fixtures 1 CPU 3G 30s, 2–6 CPU-s .0017 CPU-h and .85 GiB RSS vs 1.5s/.4 GiB. Single GPU projection via mlq + gpuscope 2 CPUs priority 2, 5 GiB host 7 GiB device, 27s on the actual six checkpoints. Estimate 6–14 GPU-s and .004 CPU-h vs ~4s authentication, process RSS 3.5 GiB against 1.5 GiB plus mapped weights, device 3.2 GiB against 1.7 GiB weights and a batched output. CPU grade 2 CPUs 5 GiB 52s via cpujob, forecast 6–17 CPU-s .0048 CPU-h, 2.2 GiB RSS vs 3.5s/.8 GiB for imports, reading the prior grade and signed score tapes and uncertainty. No full catalogue model replay. Retain only registered mechanistic artifacts.

### 2026-12-12 · Address and margin checks

38316 authenticated both fixed panels and emitted 804 unique owner IDs and independently sorted physical addresses. Axes receipt `d4df94c86f0e2f07013b5f1320e38160269e8a99068415ac8275433d823350d0`. CPU 2.02s, .816 GiB peak RSS, .445 GiB sampled anonymous. Before projection add the sum of the changed-bit signed evidence for each endpoint without candidate normalization as an intermediate comparison. This distinguishes loss of direction during aggregation from loss when applying the explicit norm. Report raw replay disagreement and score difference against the parent tape, retaining original FP32 decisions for the native reference. The GPU projects all 804 × 804 cells for each pair of independently sorted axes. No query-to-answer key, pair identity or measurement metadata enters the GPU score.

### 2026-12-12 · 38324 and 38326

Three fixtures passed in 1.99 pytest seconds (.46 GiB sampled anonymous). They cover a shared preference at fixed assignment gap, independent address order and empty feature sets, and a learned component overturning an explicit win with detection of a corrupt reference. 38326 used fit `1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a`, command `python -u -m scripts.discovery.exchange_read --fit FIT` inside the declared GPU lease. Inputs loaded in 2.402s, measured projections .438s and archival .198s. Process 4.019 CPU-s, 2.057 GiB RSS, 1.140 GiB sampled anonymous and 1.729 GiB GPU reserved. Receipt `e6716461b27fb8aaa4fae5865ae351ff0f96be91312684b1a786d9f5f10b790b`, read.npz payload `e322f95a39037796d2225ddd1bc54b6b0d132d5f21bb3cfe7fb1757b028fa144`. The archived matrices are uncensored over the sorted axes. The original scorer and its source digests are unchanged.

### 2026-12-12 · 38329 held measurement

[Matched score and feature audit](../../data/tmp/discovery_exchange_read_20261212/grade.json) SHA-256 `c30d231439d757269ba76d3d13371d7c8649d0681d240c4eb1456c698d44084f` against [38327](2026-12-12_discovery_challenge-issue.md) `cf9d87eb2f8a6cc5aa8b97713b2b6331f2748d22aed6e317b2b2e5a661910d2c`. CLI as in projection with `--read PROJECTION_HASH --issued SCORE_HASH` under the CPU grade budget. Every native both-correct decision reproduced across the six independent networks. Maximum score error 1.34e−5 against the issued tape, 1.15e−5 between the separate branch sum and this replay. No pair had an empty contrast. CPU 3.386s, RSS 1.286 GiB and .510 GiB sampled anonymous.

169 acquisition-matched pairs in 150 connected groups. The three feature probabilities average over changed bits within each pair, then over pairs. BCE in nats. Pooled, explicit and complete are counts where the correct drawing wins both comparisons. Lost and rescued refer to moves from the explicit score to the actual complete score including the learned contribution.

| Model | Assignment | Both signs | BCE | Midpoint cost | Pooled | Explicit | Lost | Rescued | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired | .56474 | .07995 | .94397 | .27241 | 28 | 33 | 11 | 27 | 49 |
| Exchange | .56706 | .08609 | .93572 | .26460 | 30 | 38 | 13 | 26 | 51 |
| Risk | .56036 | .07796 | .91352 | .23926 | 30 | 32 | 10 | 31 | 53 |
| Acquisition | .56493 | .08263 | .94473 | .27248 | 28 | 33 | 8 | 28 | 53 |
| Tower | .57525 | .09943 | 1.06702 | .40411 | 32 | 38 | 7 | 14 | 45 |
| Joint | .57105 | .09316 | .99152 | .32408 | 38 | 41 | 13 | 20 | 48 |

Exchange minus paired assignment +.00232 [−.00117,+.00580], both signs +.00615 [+.00234,+.00996], BCE −.00824 [−.01119,−.00530]. The midpoint term alone shrank .00781 [.00496,.01066]. The explicit margin improved +.02959 [−.01022,+.06940] vs complete +.01183 [−.03638,+.06005]. Changes in both signs and log loss were much smaller than predicted. At 438 pairs in 318 connected groups the corresponding sign change is +.00580 [+.0034,+.0082] with 99 vs 91 explicit double wins, yet 124 vs 124 complete. The full scores rescued 55 vs 62 and lost 30 vs 29. Neither set of pairs establishes a gain at the decision level. Intervals simultaneous across five comparisons for each metric within its own population.

Tower's raw midpoint cost increases .13170 [.11462,.14878] yet both signs improve .01948 [.00891,.03005]. The centered cost falls .67156→.66291 on matched pairs. The raw loss uses the coordinate scale while deployment divides by query norm. Numbers under these two normalizations need separate checks.

### 2026-12-12 · Exploratory scale decomposition before reading norms

Records search on logit scale and exchange found no conditional coordinate normalization check for the 804 endpoints. Predict that changing query logit norms explains over half the .12305 raw BCE penalty of tower relative to paired, since a scale change can reverse BCE without reversing independent signs. Cross each arm's row norms with the control directions and vice versa, averaging the two orders of substitution for each factor. Keep raw logits and the common deployed norm 40 as distinct readings. These are post-grade coordinate diagnostics, no re-ranking, combined model or new selection. Use the existing projection only. CPU fixtures 1 CPU 3G 29s, expect 1.5–5 CPU-s .0014 CPU-h, .8 GiB RSS vs 1.4s/.4 GiB minimum imports. Grade via cpujob 2 CPUs 4G 35s estimated 3–10 CPU-s .0028 CPU-h, 1.4 GiB RSS against 2s/.75 GiB imports and signed metadata reads. No new persistent data.

### 2026-12-12 · 38333 distinguishes strength of activation from direction

[Scale probe](../../scripts/discovery/exchange_scale.py) under cpujob, report in `mlq logs 38333`. The 38332 synthetic test passed in 1.83 pytest seconds and .47 GiB sampled anonymous. It checks pure scale, pure rotation, reversing the comparison and rejecting a zero vector. The full read reproduced every previous conditional BCE within 1e−10 in both populations. 4.52 CPU-s, 1.164 GiB RSS and .678 GiB sampled anonymous.

Feature loss on the same 169 matched pairs. Norm averages endpoints within each pair. Changes are nats relative to paired. The scale and direction terms sum to the raw change, up to rounding. The last column uses the explicit vector at actual retrieval norm 40, before any candidate pooling.

| Model | Raw norm | Scale change | Direction change | BCE at norm 40 |
|---|---:|---:|---:|---:|
| Paired | 169.34 | 0 | 0 | .70424 |
| Exchange | 175.26 | +.01469 | −.02293 | .70238 |
| Risk | 137.95 | −.08547 | +.05502 | .70961 |
| Acquisition | 170.05 | +.00249 | −.00172 | .70414 |
| Tower | 274.65 | +.26332 | −.14027 | .69537 |
| Joint | 218.92 | +.12436 | −.07681 | .69826 |

Tower's scale term +.26332 [+.24452,+.28212] more than explains the raw increase +.12305. Its direction term is −.14027 [−.16230,−.11824]. At norm 40 its loss improves −.00887 [−.01081,−.00692]. The same sign holds on all 438 pairs, .70587→.69693. Risk looked best on raw BCE while carrying the least useful direction under this diagnostic. Every matched mean at norm 40 remains above ln(2) = .69315 for a constant half probability. The query coordinates are not trained to be calibrated at this norm, and this observation need not predict the ordering of a complete drawing. It exposes a scale change that the search would remove automatically. See [idea revision](../ideas/conditional-bit-exchange.md).
