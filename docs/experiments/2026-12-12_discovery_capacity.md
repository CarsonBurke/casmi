---
date: 2026-12-12
line: discovery
arm: capacity
status: running
result: unknown
topics: inverse, architecture, neural-ranker, eval-protocol
code: src/casmi/inverse/capacity.py, tests/test_inverse_capacity.py
---

## 2026-12-12 · Where does the remaining query evidence disappear?

[38328](2026-12-12_discovery_tower.md) gained .02033 RR from expanding the spectral hidden width 256 → 1,024. The learned comparison remained 256 coordinates. Its linear surrogate participation fell from 57.87 to 50.93 even though the effective rank of the spectral map grew from 169 to 530. [38151](2026-12-11_discovery_isomer-weights.md) projects .8889 of the shared preference on 441 close isomer pairs onto this learned score. [Local interactions](2026-12-11_discovery_local-model.md) changed the geometry of both sides and overfit. Records search for 768-wide candidates and tower bottlenecks found no prior independent ablation of the learned score width on this catalogue.

**Mechanism.** Test [spectral evidence through candidate comparison](../ideas/inverse-query-rank.md) on both axes. Increase the spectral encoder alone to 2,048. Separately increase the candidate representation, residual network and learned comparison to 1,024. The latter can discriminate beyond a linear projection from 9,216 bits to 256 without compressing the latent score back to 256. Preserve the starting spectral residual and odds weights against the corresponding spectral-only treatment. Keep the 40 and 24 normalizations, molecular prefix, observation IDs and all candidate precomputation independent of the spectrum. No per-candidate mixture, decision fitting or model averaging.

| Treatment | Spectral inputs | Spectral width | Learned score width | Parameters | Predicted RR@25 | Predicted double wins of 169 |
|---|---:|---:|---:|---:|---:|---:|
| Matched control 38315 | 65,536 | 1,024 | 256 | 87,835,392 | .561678 measured | 45 measured |
| Wide | 65,536 | 2,048 | 256 | 189,823,744 | .566 | 47 |
| Structure | 65,536 | 1,024 | 1,024 | 99,640,320 | .574 | 54 |
| Recurrence | 69,632 | 1,024 | 256 | 92,029,696 | .568 | 50 |
| Replay | 65,536 | 1,024 | 256 | 87,835,392 | .570 | 49 |
| Adaptive | 69,632 | 2,048 | 1,024 | 210,803,712 | .582 | 58 |

These are architecture predictions alongside the integrated lead's protocol. Width-only contrasts are Wide and Structure. The treatment with both increases also changes the input and training protocol. Do not assign its change to either width. All grades need representative identity, explicit ties, every miss and joint family intervals on 18,038 TRAIN development owners. No reserve or leaderboard claims. Larger coordinate count allows higher rank but the normalized latent also has lower random logit variance at initialization and costs additional compute. Representation size is only one explanation of any gain.

**Resources.** CPU fixtures through cpujob 1 CPU, 3 GiB cap, 30s. Estimate 3–6 CPU-s ≤.0017 CPU-h, 1.1 GiB RSS and .55 GiB anonymous vs 1.7s/.4 GiB imports. Use meta tensors for all full-width models and tiny data for gradients. Model weights plus optimizer and gradients 1.31 GiB for control, 3.14 GiB for Adaptive. Serialization ~2.53 GiB total for five arms. Hardware floor includes the 38315 18.62s measured control, ~5.4 additional GFLOP for each 1,024 × 1,024 query projection counting backward, and 1,024-wide learned candidate products. Lead owns integrated admission and measures all real shapes before full fits. Forecast 32–45s of training per wide arm from spectral compute and optimizer bandwidth, 20–32s per normal spectral arm. No separate GPU jobs.

### 2026-12-12 · Interface and verification

38339 passed seven fixtures in 1.28 pytest seconds, 2s elapsed and .34 GiB sampled anonymous. [Factory](../../src/casmi/inverse/capacity.py) SHA-256 `1bc5ca36f140391592dbbefeddc33b6d27a7cf6ba1fbc43762c7b8b599e2310b`. Verified all five parameter counts from full meta constructions, strict checkpoint loads, invalid input axes, fixed explicit logits, normalized structural evidence and FP32/BF16 parity between direct scores and the frozen-bit optimized backward. Learned suffix and query both receive gradients beyond the original coordinates. Corrected cost of the learned query projection in Structure, 6.44 GFLOP per 1,024-row step including backward, +4.83 over the corresponding control. GPU profile and timings belong to [adaptive-fit](2026-12-12_discovery_adaptive-fit.md).

### 2026-12-12 · Static comparison before outcome access

Follow up [38325](2026-12-12_discovery_tower.md) on the mechanism that motivated the structure arm. Before reading the scores, predict Structure effective learned linear product rank above 85 compared with Tower's 50.93, over 10% of its squared singular value mass beyond 256 and a larger rank than Wide. Predict Wide explicit product participation above 110 vs 99.88 for Tower. Calculate the Frobenius cosine between both linear products to check for convergence onto the same evidence. I predict positive similarity below .9. This does not estimate either term's actual contribution after nonlinear hidden states, biases, priors and normalization. Any transfer evidence must come from the independent grade.

Use the signed archives without invoking the networks or obtaining observations. Compute MᵀM once for each selected model and reuse it for all quantities. For Q and W the two squares are at most 1,024 × 1,024. Compare against direct rectangular products on tiny synthetic cases via cpujob 1 CPU, 3 GiB cap 30s, expected 2–5 CPU-s and .9 GiB RSS vs 1.6s/.4 GiB imports. For the full read use 2 CPUs, 5 GiB, 85s. Expected 17–41 CPU-s (.0114 CPU-h), 3.2 GiB RSS including mmap and 1.4 GiB anonymous based on 38325. Lower estimate ~9 CPU-s and ~1.3 GiB given ~1.7 TFLOP projection work and one memory-mapped active table larger than 500 MiB. No new products. Record aggregate measurements here.

### 2026-12-12 · Measured capacity and training

[38350](2026-12-12_discovery_adaptive-fit.md) produced 2,720,764,405 bytes across five separate complete models. Each took 1,680 updates. Weight inspection synthetic checks 38352 passed 2/2, .42 GiB sampled anonymous. [38359 static diagnostic](../../scripts/discovery/capacity_weights.py) SHA-256 `c0534231f6d24abd4caedef62ac81d16333fee6d4903f70b115154632a7033c8`, 38.07 CPU-s, 3.176 GiB peak RSS including mappings, .609 GiB sampled anonymous and 1.464 GiB cgroup including page cache. No new outputs. Reproduce with `scripts/host/cpujob --mem 5G --threads 2 --name capacity-weights --time-limit 85s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.capacity_weights --fit 6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9`.

| Model | Epoch timers, s | Final training BCE | M | L | Q | W | Explicit rank | Learned rank | Explicit beyond 256 | Learned beyond 256 | Alignment |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tower | 18.62 | .04576 | 530 | 441 | 175 | 102 | 99.88 | 50.93 | 24.70% | 0 | .254 |
| Recurrence | 20.11 | .04223 | 548 | 427 | 173 | 100 | 103.16 | 49.42 | 25.26% | 0 | .256 |
| Replay | 20.54 | .04580 | 532 | 441 | 175 | 103 | 98.81 | 50.86 | 24.70% | 0 | .252 |
| Wide | 27.23 | .03660 | 829 | 677 | 174 | 96 | 90.54 | 46.00 | 31.87% | 0 | .199 |
| Structure | 25.36 | .04428 | 542 | 426 | 304 | 147 | 93.34 | 52.24 | 24.81% | .60% | .287 |
| Adaptive | 37.69 | .03070 | 897 | 631 | 329 | 142 | 93.78 | 46.89 | 33.13% | .53% | .233 |

Each of M, L, Q and W gives participation of the raw matrix as [defined earlier](2026-12-12_discovery_tower.md). The primary rank forecast failed. Independently enlarging the learned coordinates made Q and W substantially broader, yet their composition with M placed just .60% of squared singular-value mass beyond 256. Even on the explicit path M Lᵀ the participation ratio fell while the tail widened. This can occur when a few leading modes gain alongside many weak modes. All linear alignments stayed positive and below .3. [A proposed objective](../ideas/inverse-direction-coverage.md) targets the actual normalized vectors. Its value remains unmeasured.
