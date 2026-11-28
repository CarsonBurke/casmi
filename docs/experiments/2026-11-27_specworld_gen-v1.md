---
date: 2026-11-27
line: specworld
arm: gen-v1
status: planned
result: unknown
topics: writer, generation, training-recipe, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specworld_generator_20261127
---

## 2026-11-27: gen-v1 (specworld)

### Prediction and protocol

The [editor-v1 protocol](2026-11-27_specworld_editor-v1.md) verified the three blind rosters and used a bounded graft, relocation and bond-order menu. The [one-step idea](../ideas/one-step-deep-generator.md) predicts a path to truths outside that menu. The [writer portfolio](2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md) reaches 365/439 W1 disjoint queries as a three-engine union. Our first hypothesis is that full-graph decoding can recover some keys outside the editor menu, with invalid whole graphs and slot alignment likely to dominate losses on larger formulas. Compare with the archived SFT prefixes on identical formula menus. Confirm arbitrary ring closure separately on a controlled network fixture.

Train a conditional graph VAE from random weights jointly with the shared SpecAnalogTrunk on measured V4 spectra and packed graphs. Reuse the packed order within each element. The formula fixes the heavy-atom inventory. Draw one correlated latent per graph and decode all bonds and charges together in one pass. Sanitize, require one connected nonradical molecule with the requested element counts, canonicalize both keys, and keep first occurrences up to 24 issued proposals. Train with supervised reconstruction of bonds, charge and hydrogen counts, and a Gaussian posterior KL. This component fit has no retrieved analogs, residual features, or external initialization. V4 physical owner, key, and copy-closed scan checks apply. H2 remains sealed.

Select the checkpoint on minimum held reconstruction-plus-KL loss. A Blake2s hash of each metric key reserves one of 64 buckets for development, with a fixed acquisition and noise evaluation every 800 updates. The minimum is 8,000 steps. Stop after four consecutive looks without a 0.2% relative improvement from the last significant best. At 24,000 updates, continue with the same optimizer, EMA and data stream if plateau has yet to trigger, up to a 48,000-update cap. Record convergence status at termination. Batch size 32, up to three signed acquisitions and 48 peaks per scan. CPU preflight 28087 verified 236,660 fit and 3,740 held measured owners, 1,575,873 and 25,825 scans respectively, and zero graph exclusions.

Read raw @16/@48 exact-key recall, formula validity and distinct valid keys on all 439 W1 donor-disjoint parent-absent, 500 NP500 and 204 z_np blind queries. Reuse the editor-v1 panels, physical rosters and formula menus, then apply the checkpoint's three-scan and 48-peak caps. Keep unsupported queries in the denominator and labels outside sampling. Report shared-trunk CUDA time and full sampling wall time including graph checks. Compare exact keys against the signed bounded editor's seeds plus actions. Compare nonempty Murcko scaffolds against that query's signed seed scaffolds. Export raw signed V4 fit and held sampler attempts with digest-bound checkpoint and ledger, keeping invalid, repeated and unissued attempts visible.

### Analytic minimum and preflight

The 4,948,366 FP32 parameters require 98,967,320 resident bytes during optimization for weights, gradients, AdamW moments and EMA. CPU preflight measured 0.95 GiB peak anonymous memory including the runtime, signed roster and mmap metadata. The first four B32 batches require 59.35–89.23 GFLOP of unpadded forward and backward matrix operations per update. The current padded shapes instead imply 104.39–120.85 GFLOP, before optimizer, compilation and input overhead. Across 24,000 updates this implies roughly 1.4–2.1 PFLOP at those unpadded workloads, before checkpoint selection. Each warm update needs one shared spectrum forward/backward, one graph posterior and decoder forward/backward, and an optimizer update. Profiling must measure padding, warm device/wall time, input wait, host memory and CUDA peaks to size the full job. The largest graph requires a finite serving atom cap of 96. Profile priority 2 with expandable segments, 12 warm steps and 20 measured real batches.

Before the GPU profile, CPU job 28099 verified joint atom and peak bucketing. On its first 12 populated B32 batches the padding ratio was 1.007–1.093, with 55.08–105.17 GFLOP of real work and 84–144 KB of input per update. The estimate predates a declared loss correction from rebalanced edge classification to bond-presence BCE plus conditional bond-type CE. The correction removes the artificially favorable edge prior from dense-pair decoding. It adds one rank-16 pair head and 4,129 parameters, bringing the persistent optimization floor to 99,049,900 bytes. The profile records corrected FLOP and padding estimates.
