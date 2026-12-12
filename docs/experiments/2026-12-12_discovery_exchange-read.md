---
date: 2026-12-12
line: discovery
arm: exchange-read
status: running
result: unknown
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
