---
date: 2026-12-12
line: discovery
arm: atom-whiten
status: planned
result: unknown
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
