---
date: 2026-12-12
line: discovery
arm: atom-tandem
status: completed
result: "41880/90/91/95 residual +.00874 held vs teacher. At .25 prospective +.00520, W1 −.00023 H1 +.00550 NP500 −.00306."
topics: training-recipe, forward-model, neural-ranker
code: scripts/discovery/atom_tandem.py
scratch: data/tmp/discovery_atom_tandem_20261212/
---

## 2026-12-12: atom-tandem (discovery)

[41825/50](2026-12-12_discovery_atom-apprentice.md) learns little after the first reader, .77755→.77504 on validation while training NLL continues falling. [41759](2026-12-12_discovery_atom-mixedtriad.md) learns a valuable standalone classifier from scratch but its update over an incumbent damages W1 and NP500. Search prior dropout found [V33](2026-12-11_v33_context-separation.md), complementary head returned none. Fit two outputs from shared candidate×ion features. One must solve all 23 choices against the original frozen prior, including classification using molecular evidence and global embeddings. The second must improve on the out-of-family K2 expert. It can use only local event associations, with explicit competition about their credibility. No direct additive shortcut from graph price or global dot product. Teach the full solution to obtain reusable spectral features despite small and noisy residuals, and learn how to use them differently under a strong incumbent. Teacher is only used as a fixed offset at the loss. Use the incumbent itself as the initial price in the exposed deployments. This differs from the weaker 41730 price used to compute attention in training and will be tested against blind, uniform and isolated comparison.
Mixed bank and 41812/13 exact prior. Select teacher-conditional validation NLL, predict .803 overall (.84 intact, .465 recovered) while full classifier remains ≥.79 overall. Predict .25 W1 +.002 H1 +.004 NP500 +.001 prospective +.004 history +.002. Controls graph classifier, full classifier, residual, initial expert, residual with uniform comparisons, residual with no relative contrasts and blind. Additional K3 interventions. Cap at first 15 of 24 scheduled passes with identical LR over those steps. First-pass optimum epoch 5 and standalone epoch 10, both overfit in later passes. 
Unit fixture host 3G 2 CPUs 36s .003 CPU-h ~1.1 GiB RSS vs .55 GiB imports. Profile 96 steps and extreme widths with 6G host 23 GiB device 2 CPUs 68s .007 CPU-h ~20 GPU-s ~3.1 GiB RSS vs 41822 measured 12.15s incl setup and 2.16 anon. Full after profile.

41863 expert shift and masking fixture passes. 41864 L24/32 10.63/12.81 ms, 98 steps incl captures 2.76s. 11.65s elapsed 14.36 CPU-s 2.93 GiB RSS 2.18 anon 18.72 device. Independent reader review confirms no direct expert gradient or offset error. Initial posterior depends on provisional graph and global scores. Teacher training uses different OOF subpartitions upstream. Only the K2 reader itself is family-disjoint for each training teacher output. 15 epochs estimated 230 GPU-s .066 CPU-h ~3 GiB RSS vs 182s training, 28s validation, 9s setup. 6G host 22 GiB device 2 CPUs 329s. Held reruns view zero batch 32 and blank physical matching and rotated assignments. 6G host 18 device 2 CPUs 70s ~17 GPU-s .006 CPU-h ~3.1 GiB RSS vs 9s setup. Exposed issue 5G host 7 GiB device 2 CPUs 57s ~16 GPU-s .005 CPU-h 3 GiB RSS vs 41851 14.89 CPU-s 2.05 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41853 11.05 CPU-s .99 anon.

### 2026-12-12 · Issued measurements

Paired held columns use teacher, graph, auxiliary full, teacher plus residual, empty physical, rotated assignments and original teacher. Exposed columns after bar use graph, full, residual, zero, uniform and isolated. The teacher is absent from the posterior used by competition. The auxiliary alone exceeds the residual on intact RR here. Teacher NLL selects early and the NP500 cost argues against export.

Fit 226.40s epoch 5 selected NLL 1.112174. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order teacher, graph, full, corrected, empty, rotated and teacher. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.77755 0.61183 0.78560 0.78628 0.77603 0.78330 0.77755 | +0.00874 ±0.00219 | 0.66334 0.05826
- intact 3537 0.81753 0.64888 0.82797 0.82420 0.81528 0.82200 0.81753 | +0.00667 ±0.00221 | 0.72038 0.03930
- retained 3531 0.81847 0.64966 0.82899 0.82515 0.81622 0.82295 0.81847 | +0.00668 ±0.00221 | 0.72161 0.03908
- recovered 456 0.43627 0.27550 0.41862 0.45766 0.43719 0.45244 0.43627 | +0.02139 ±0.00569 | 0.16886 0.21711
- control 418 0.81148 0.66523 0.82734 0.82391 0.81353 0.81670 0.81148 | +0.01243 ±0.00675 | 0.72010 0.04545
- natural 5 0.30190 0.20631 0.26190 0.30190 0.29833 0.30190 0.30190 | +0.00000 ±0.00000 | 0.00000 0.20000

Held 15.40 CPU-s 2.69 GiB RSS 1.95 anon 12.04 device reserved.


**tandem** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.002372 [-0.002444, +0.007286] 4/6 | +0.00027 -0.00206 +0.00237 +0.00000 +0.00210 +0.00108
- prospective +0.005198 [+0.002902, +0.007868] 0/12 | -0.00054 +0.00343 +0.00520 +0.00000 +0.00490 +0.00215
- w1 -0.000230 [-0.002168, +0.001329] 1/1 | -0.00004 -0.00191 -0.00023 +0.00000 +0.00003 +0.00076
- h1 +0.005501 [-0.001937, +0.016131] 0/2 | +0.00009 +0.00333 +0.00550 +0.00000 +0.00601 +0.00313
- np500 -0.003057 [-0.007107, -0.000173] 2/0 | +0.00000 -0.00923 -0.00306 +0.00000 -0.00258 -0.00083

fit 226.06 CPU-s 2.99 GiB RSS 2.21 anon 18.72 device reserved.
issue 13.45 CPU-s 2.95 GiB RSS 2.07 anon 2.29 device reserved.
grade 9.96 CPU-s 2.49 GiB RSS 0.98 anon.

