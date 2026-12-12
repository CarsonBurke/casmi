---
date: 2026-12-12
line: discovery
arm: atom-whiten
status: completed
result: "41857/77/78/81 held joint .80222 vs .80021 same independent bids. .25 prospective +.00659 [+.00183,+.01146], W1 −.00379 NP500 −.00813"
topics: architecture, forward-model, neural-ranker
code: src/casmi/inverse/ion_precision.py
scratch: data/tmp/discovery_atom_whiten_20261212/
---

## 2026-12-12: atom-whiten (discovery)

Search whiten peak and redundant peaks found no direct precedent. [V35 covariance](2026-12-11_v35_relation-mechanism.md) removal changed one winner across two 1,024-scan probes. [IsoFormer](2026-11-24_gemini_isoformer-stage1-axial-ab.md) benefited from comparative attention. Here factor uncertainty of each observation by how similar its diagnostic contrast is to other observations over the plausible molecules. Let D be the signed reaction signatures of shape K × P after centering over molecules, multiplied by square roots of molecular probability and observation weight. Apply the inverse of I + DᵀD to the square root of observation weight and integrate the local bids with the resulting weights. Exact Woodbury solve per head. Positive semidefinite covariance, negative effective weights possible. Learn bounded signatures jointly with bids from oriented events and assignment scores. Correcting shared directions matters only if they describe errors in addition to common signal. Compare no correction with the same bids, diagonal-only covariance, and uniform candidate measure.
[41759](2026-12-12_discovery_atom-mixedtriad.md) mixed 23-way K3 architecture and prior. Keep held-independent donors, auxiliary objectives and optimizer schedule as in that study. Test standalone internal and incremental exposed. Predict .850 intact .464 recovered, ≥.003 held advantage vs independent bids, .25 deltas +.006 history +.007 prospective −.002 W1 +.001 H1 −.003 NP500. No protected access.
CPU tiny double, permutation, gradient and masking tests 3G 2 CPUs 37s .003 CPU-h 1.1 GiB RSS vs .55 imports. GPU representative synthetic shape 64 × 4 × 23 × 128, inverse forward/backward profile in graph capture, 3G 5 GiB device 2 CPUs 43s .003 CPU-h ~7 GPU-s ~1.4 GiB RSS vs 2s CUDA load, 100 × ~.35ms kernels and cold cuBLAS. Full profile after fixture.

41833 CPU value, gradient, permutation, mask, repeat pass. 41834 torch.linalg.solve_ex requests CUDA context synchronization even with check_errors disabled, invalidating capture. Replace with one warp per SPD system and implicit gradient. Compare K15 and K23 values and both input gradients to torch.linalg.solve and replay the same timing. 3G host 5 GiB device 2 CPUs 46s .004 CPU-h ~11 GPU-s 1.6 GiB RSS vs 2s CUDA plus two kernel specializations. Repeat CPU fixtures same estimate.

41837 K15/K23 inverse and both gradients pass tolerances vs independent dense solve. CUDA graph 100 replays .284 ms forward and backward for complete precision operation. 1.83 CPU-s 1.48 GiB RSS .92 anon .21 device. 41839 CPU tests pass again. Profile 6G host 23 GiB device 2 CPUs 67s .007 CPU-h ~19 GPU-s ~3.3 GiB RSS vs 41822 12.15s including 10s setup, 2.16 anon, 18.78 device. Include real training 96 updates and widest rows, validation examples.

41841 L24/32 10.66/12.85 ms. 98 steps 3.18s. Setup included 13.88s 16.91 CPU-s 3.04 GiB RSS 2.29 anon 18.80 device. Forecast 361 GPU-s .103 CPU-h ~3.1 GiB RSS vs 295s training + 45s validation + 11s initialization, 2.29 GiB anon. 6G host 22 device 2 CPUs 473s. Held analysis 6G host 18 device 2 CPUs 70s ~16 GPU-s .005 CPU-h ~3.1 GiB RSS vs 9s setup and rerunning 4,411 at batch 32. Exposure 5G host 7 GiB device 2 CPUs 57s ~15 GPU-s .005 CPU-h 3 GiB RSS vs 41772 10.52 CPU-s 2.07 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41773 9.45 CPU-s 1.08 anon.

### 2026-12-12 · Issued measurements

The last held column is the uncorrected bid sum. Discounting helps intact +.00319, costs .00449 on recovered. Versus an independent sum on W1 and NP500 the gain is .00292/.00393 but comparing against the anchor loses. Other cells differ in sign. K3 41759 without learnable covariance obtained .80538. Exposed columns graph, global, joint, uncorrected, uniform covariance and diagonal only. No release.

Fit 363.43s epoch 10 selected NLL 0.964822. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and uncorrected. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.60694 0.61007 0.66738 0.80222 0.63599 0.74389 0.80021 | +0.19529 ±0.00595 | 0.68511 0.04489
- intact 3537 0.64441 0.64727 0.70578 0.84279 0.67192 0.78387 0.83960 | +0.19838 ±0.00621 | 0.74555 0.02629
- retained 3531 0.64519 0.64805 0.70661 0.84379 0.67269 0.78481 0.84057 | +0.19861 ±0.00622 | 0.74681 0.02634
- recovered 456 0.27062 0.27042 0.32091 0.45421 0.31138 0.39046 0.45870 | +0.18359 ±0.01227 | 0.16228 0.19956
- control 418 0.65673 0.66580 0.72040 0.83859 0.68606 0.79113 0.83949 | +0.18186 ±0.01714 | 0.74402 0.03349
- natural 5 0.20988 0.20909 0.24396 0.28167 0.24675 0.25746 0.29833 | +0.07178 ±0.04686 | 0.00000 0.00000

Held 15.88 CPU-s 2.84 GiB RSS 2.11 anon 12.04 device reserved.


**whiten** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.004728 [-0.001401, +0.011761] 7/11 | -0.00106 +0.00257 +0.00473 +0.00288 +0.00396 +0.00281
- prospective +0.006589 [+0.001829, +0.011457] 11/26 | +0.00115 +0.00315 +0.00659 +0.00707 +0.00657 +0.00713
- w1 -0.003791 [-0.008342, -0.000137] 8/3 | -0.00012 -0.00213 -0.00379 -0.00671 -0.00342 -0.00548
- h1 -0.000328 [-0.007288, +0.008474] 0/1 | -0.00093 -0.00560 -0.00033 +0.00048 +0.00226 +0.00048
- np500 -0.008135 [-0.014326, -0.002933] 6/0 | -0.00178 -0.00233 -0.00813 -0.01206 -0.00823 -0.01206

fit 359.45 CPU-s 2.98 GiB RSS 2.23 anon 18.80 device reserved.
issue 10.64 CPU-s 3.15 GiB RSS 2.25 anon 2.25 device reserved.
grade 9.66 CPU-s 2.52 GiB RSS 0.93 anon.

