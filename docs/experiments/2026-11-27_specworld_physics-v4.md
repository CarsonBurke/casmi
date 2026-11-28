---
date: 2026-11-27
line: specworld
arm: physics-v4
status: planned
result: unknown
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, scripts/specworld/train_physics.py, scripts/specworld/physics_data.py
scratch: data/tmp/specworld_physics_v4_20261127
---

## 2026-11-27: Native-sized affine item head and multi-epoch signed fit

The [v3 assay](2026-11-27_specworld_physics-v3.md) recovered 67.6% of the v2 NP500-table gap and passed .095 permutation MRR. The v3 checkpoint already used width 128 and the signed loader already used square-root intensity weighting. Its residual score varied by less than 1.1e−6 of exact evidence at the median within-bag scale. The [V4.0 record](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) gives the native acquisition-conditioned head and a 12-pass incumbent. Predict improvement over v3 on every right-spectrum panel. Replacement requires NP500 table and K128 ≥ .600, W1 ≥ .310, H1 K128 ≥ .220 and NP500-table perm ≤ .090. Report K128 chemistry and median within-query Spearman separately. H2 stays sealed.

Keep the shared graph trunk, cut/cascade encoder, signed 0–3-cut support, and calibrated density. Use width 128, full affine FiLM and the native GELU–Linear–LayerNorm–GELU item block with 42 logits (±3 H transfer, 0–2 water losses, proton and retained carriers). Run the candidate-blind native-size PeakNoise architecture, width 128 with two set-pooling layers. The decision score is exact likelihood. Softmax probability spent on peaks with no observed match lowers the exact score. Continue returning signed peak residuals, missing probability and observed-capped atom attribution. The assay does not train the spectrum trunk or a separate residual scorer.

Train from scratch on the same signed V4 corpus, holding out whole formulas from the fit for the stopping probe. Rotate acquisitions over up to four owner epochs; Train at least three whole owner epochs. Stop after that minimum if the fixed internal probe NLL fails to improve by .01 nats per owner over the selected epoch in one complete epoch. Select the best admitted NLL and record the exact and tie-neutral rank probe metrics at every epoch. The seed slate and matched wrong donors use the same signed data and loss. Selection uses the internal probe only. Replay the selected signed fit on all five fixed outer panels once.

Before the GPU profile, audit packing on 240,400 signed owners. Exact candidate-slate fragment offsets give the target padding buckets. Read about 7.7 MB of compact candidate offsets, sort one bounded window at a time and calculate two passes of batch maxima. Predict a 20–35% reduction in fragment slots at B8/K4, 6–15 CPU-s, and 0.8–1.2 GiB host memory. No persistent tape.

Profile 20 warm updates at B16/K4 with fragment-lane and peak bucketing. At ~14,000 live fragments, the retained v3 cascade adds ~28 GFLOP/update including backward and the item MLP adds ~2 GFLOP. The molecule trunk adds approximately 13–20 GFLOP. At 30–90 TFLOP/s the useful projection floor is ~.5–1.7 ms; padding, mass kernels and scatters dominate actual GPU time. Predict 45–100 ms wall per warm update, 4–7 GiB peak host anon and 4–10 GiB VRAM for the initial shape sample. Profile with an 8G host scope, 11 GiB VRAM and a 12-minute compile-inclusive cap. Inspect the largest admitted fit geometry separately before selecting fit and held lease sizes.
