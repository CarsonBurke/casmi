---
date: 2026-11-27
line: specworld
arm: physics-v3
status: planned
result: unknown
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, src/casmi/specworld/fragment_cascade.py, src/casmi/specworld/ion_match.py, scripts/specworld/train_physics.py
scratch: data/tmp/specworld_physics_v3_20261127
---

## 2026-11-27: Cut chemistry and calibrated fragment cascade

The [shared-trunk v2 assay](2026-11-27_specworld_physics-v2.md) scored .336 NP500 table versus .597 for signed Forward-v4.0. Its residual weakly changed ranking and its exact-only read scored .337. The [Flagship V4 record](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) documents gains from cut/complement and inter-fragment competition, using 12 signed corpus passes. V2 already used a fixed in-window Gaussian. V3 tests learned instrument-dependent mass calibration, learned cut chemistry, fragment cascade messages and matching the incumbent's 0–3-cut graph support together. Predict the exact channel improves on each v2 right-spectrum panel. The assay measures how much of the gap this treatment closes under one owner-balanced epoch. The cut, calibration and support changes are bundled, and V4's higher acquisition exposure remains a confound.

Module 2 still consumes the shared MolTrunk and SpecAnalogTrunk states. Native packed cut-bond IDs resolve to oriented endpoint and bond-order/conjugation/ring features. Fragment embeddings combine inside attention, outside atom pool, cut count, elemental counts and the global molecule state. Two sparse bidirectional message blocks read strict containment parents/children, cleavage complements and fragments of equal formula. Use 0–3-cut support for the component fit and held replay to test against incumbent support. Existing unified collators continue to admit a 2-cut configuration for explicit comparison and constrained candidate generation.

Train native domain/polarity mass offsets, per-domain relative precision and an absolute precision term under the V4 Gaussian equation. The generalized sparse likelihood uses the same Gaussian arithmetic as native `match_likelihood` and retains H transfer, water losses, both carriers and fixed C/S/Cl/Br isotopes. All eligible isotope-ion edges contribute density. Probability, missing mass and signed atom attribution use a conserving nearest-centroid assignment. Candidate-blind peak noise and the intensity-centered unexplained TIC read remain in the model. Fit generative and same-formula contrastive scores plus the v2 matched-null penalty. No pretrained weights.

Use all 240,400 signed owners, one deterministic physical acquisition per owner and existing matched wrong controls. H2 is sealed. Compare the full joint score and same-checkpoint exact read to archived Forward-v4.0 on the five registered panels. The replacement thresholds are W1 ≥ .310, NP500 table ≥ .600, H1 K128 ≥ .215 and table-perm ≤ .095. Report rho and chemistry slices, including sodium on K128.

Profile 20 post-compile updates with B=8, K=4, physical width 128, three loading workers, no dense fragment-by-fragment attention. V2 measured 25.27 live encoder GFLOP, 72.28 padded and 2,049 live 0–2-cut fragments in that geometry. Estimate 4,000–7,000 live 0–3-cut fragments across the views. Two message blocks add about 2.0 MFLOP of projections per fragment including backward (8–14 live GFLOP, before the cut encoder and measurement head). The useful matmul floor is about .4–1.6 ms at 30–90 TFLOP/s. Padded isotope geometry, scatters and sparse mass edges dominate the measured wall. Predict 35–90 ms per warm update and 4–7 GiB peak host anon with compilation. Profile declaration 8G host scope and 6 GiB VRAM, with a 12-minute compile-inclusive gpuscope lease. Derive full fit and held replay declarations from the profile.
