---
date: 2026-12-12
line: discovery
arm: atom-tandem
status: planned
result: unknown
topics: training-recipe, forward-model, neural-ranker
code: scripts/discovery/atom_tandem.py
scratch: data/tmp/discovery_atom_tandem_20261212/
---

## 2026-12-12: atom-tandem (discovery)

[41825/50](2026-12-12_discovery_atom-apprentice.md) learns little after the first reader, .77755→.77504 on validation while training NLL continues falling. [41759](2026-12-12_discovery_atom-mixedtriad.md) learns a valuable standalone classifier from scratch but its update over an incumbent damages W1 and NP500. Search prior dropout found [V33](2026-12-11_v33_context-separation.md), complementary head returned none. Fit two outputs from shared candidate×ion features. One must solve all 23 choices against the original frozen prior, including classification using molecular evidence and global embeddings. The second must improve on the out-of-family K2 expert. It can use only local event associations, with explicit competition about their credibility. No direct additive shortcut from graph price or global dot product. Teach the full solution to obtain reusable spectral features despite small and noisy residuals, and learn how to use them differently under a strong incumbent. Teacher is only used as a fixed offset at the loss. Use the incumbent itself as the initial price in the exposed deployments. This differs from the weaker 41730 price used to compute attention in training and will be tested against blind, uniform and isolated comparison.
Mixed bank and 41812/13 exact prior. Select teacher-conditional validation NLL, predict .803 overall (.84 intact, .465 recovered) while full classifier remains ≥.79 overall. Predict .25 W1 +.002 H1 +.004 NP500 +.001 prospective +.004 history +.002. Controls graph classifier, full classifier, residual, initial expert, residual with uniform comparisons, residual with no relative contrasts and blind. Additional K3 interventions. Cap at first 15 of 24 scheduled passes with identical LR over those steps. First-pass optimum epoch 5 and standalone epoch 10, both overfit in later passes. 
Unit fixture host 3G 2 CPUs 36s .003 CPU-h ~1.1 GiB RSS vs .55 GiB imports. Profile 96 steps and extreme widths with 6G host 23 GiB device 2 CPUs 68s .007 CPU-h ~20 GPU-s ~3.1 GiB RSS vs 41822 measured 12.15s incl setup and 2.16 anon. Full after profile.

41863 expert shift and masking fixture passes. 41864 L24/32 10.63/12.81 ms, 98 steps incl captures 2.76s. 11.65s elapsed 14.36 CPU-s 2.93 GiB RSS 2.18 anon 18.72 device. Independent reader review confirms no direct expert gradient or offset error. Initial posterior depends on provisional graph and global scores. Teacher training uses different OOF subpartitions upstream. Only the K2 reader itself is family-disjoint for each training teacher output. 15 epochs estimated 230 GPU-s .066 CPU-h ~3 GiB RSS vs 182s training, 28s validation, 9s setup. 6G host 22 GiB device 2 CPUs 329s. Held reruns view zero batch 32 and blank physical matching and rotated assignments. 6G host 18 device 2 CPUs 70s ~17 GPU-s .006 CPU-h ~3.1 GiB RSS vs 9s setup. Exposed issue 5G host 7 GiB device 2 CPUs 57s ~16 GPU-s .005 CPU-h 3 GiB RSS vs 41851 14.89 CPU-s 2.05 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41853 11.05 CPU-s .99 anon.
