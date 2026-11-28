---
date: 2026-11-27
line: specworld
arm: physics-v5
status: planned
result: unknown
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, training-recipe, speed
code: src/casmi/specworld/packed_physics.py, scripts/specworld/train_physics_v5.py, scripts/specworld/evaluate_physics_v5.py
scratch: data/tmp/specworld_physics_v5_20261127
---

## 2026-11-27: Packed positive-only HybridFragPhysics

The [v4 assay](2026-11-27_specworld_physics-v4.md) spent 4,215 s on 953,416 acquisition visits and scored .528 NP500 table and .117 H1. [Guarded Forward-v3](2026-11-26_forward-v3_guarded-full-model.md) spent 303.5 s on 4,805,094 physical draws using two packed shapes and positive likelihood alone. It scored .562 NP500 table, .154 H1, .08679 perm and .15410 rho. [Forward-v4.0](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) added the oriented cut/cascade head and trained for 12 full passes. This arm combines dense physical exposure, removal of contrastive and wrong-view loss, and the native packed architecture. The comparisons do not isolate any one cause.

Train fresh weights on three full passes of the exact signed 1,601,698-scan tape. Use the six-layer d256 eight-head native molecule encoder with q/k RMS normalization, ReLU², zero-initialized residual projections, full atom categories and cut-bond geometry. Reuse the native oriented cut, complement and same-formula cascade operators, affine item head and candidate-blind PeakNoise(128,2). Native acquisition conditioning includes adduct, instrument, polarity and precursor m/z. Add a zero-initialized correction indexed by all finite CE ordinals. Apply .35 complete CE dropout and packed sqrt-intensity weights. Train on generative NLL alone. Qualify the fixed native isotope-order envelope on its existing signed hit/edge capacities. The packed molecular state bridge exposes the same trained graph encoder to the MolState interface, using a supplied retrieval-slot head.

Predict better right-spectrum ranking than v4, with held targets W1 ≥ .310, NP500 table and K128 ≥ .597, H1 K128 ≥ .216, perm ≤ .090 and median rho ≤ .15. H2 stays sealed. The held replay uses the registered native acquisition and candidate ordinals, including retained peaks and normalized sqrt weights. The v4 component used more raw peaks on some rows. Replay geometry and scoring law will remain fixed across all five panels. The previous padded wave failed its score-parity gate. A native replay optimization must independently qualify against the signed baseline before use.

Profile 96 real positive batches over both signed shapes, including two fully warm 32-step windows, before fitting. A full pass has 812 updates, about 1.014B fragment–scan pairs, 407.1M parent item rows and 459.1M signed archived edges. Fixed isotope rows can expand the parent axis by up to four-fold within those edge/hit caps. Compare actual warm wall and CUDA times, CUDA-event share and PID-specific sampled GPU utilization where available. The monoisotopic reference used about 65 ms CUDA at native cascade capacity. Predict .09–.22 s warm wall with isotope expansion, 3–6 GiB host anon plus compiler variance, and 12–22 GiB device peak. Declare 9G host and 22 GiB VRAM for profiling, with an 11-minute compile-inclusive limit. Reprice the fit after the measured profile against the 720 s wall budget.

### 2026-11-27 preflight

The current filesystem uses the registered device rebind for the unchanged signed inputs. CPU admission verified 812 updates per pass, 1,601,698 acquisitions, two fit shapes and hit cap 17. GPU profile 28362 uses that receipt. The 46 focused CPU tests passed in job 28360. The five held metadata lanes match the signed 464,268 drawings and 1,750,180 acquisition pairs. The native replay already shares candidate encoding within each tile. A pair-count audit bounds an unbounded cross-tile candidate cache to 2.13% fewer W1 fragment encodes. The prior padded-wave timing cannot be used as native replay evidence.
