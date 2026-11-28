---
date: 2026-11-27
line: specworld
arm: physics-v2
status: planned
result: unknown
topics: forward-model, architecture, shortcut-leakage, formula-adduct, eval-protocol, speed
code: src/casmi/specworld/physics.py, src/casmi/specworld/ion_match.py, scripts/specworld/train_physics.py, scripts/specworld/physics_data.py
scratch: data/tmp/specworld_physics_v2_20261127
---

## 2026-11-27: HybridFragPhysics with shared trunks

The [v1 assay](2026-11-27_specworld_physics-v1.md) lost to archived Forward-v4.0 in every right-spectrum panel. Its residual raised NP500 table-perm by .02627 over the exact channel. The four interventions are trained jointly. Predict a larger right-spectrum lift from the exact channel than from the residual, with the residual contributing less on table-perm than it did in v1. The replacement gates are expected MRR@25 > .315 W1, > .605 NP500 table, > .500 on NP500 K128 sodium and > .220 H1, with table-perm ≤ .095 and median within-query Spearman ≤ .15. Compare with archived Forward-v4.0 and the exact-only readout on all five signed panels, with formula-cluster confidence intervals and chemistry/CE slices. These simultaneous gates are ambitious because the exact support is still capped at two graph cuts.

Use real shared four-layer d=256 MolTrunk and SpecAnalogTrunk from scratch. The component assay supplies no reference-library analog tokens or rank priors. Use the frozen signed V4 role set with one deterministic acquisition per measured owner for all 240,400 owners, from 1,601,698 eligible scans. This is one owner-balanced epoch versus 48,000 sampled owner visits in v1. Same-formula candidates and genuine acquisition-matched wrong spectra follow the signed controls. H2 stays sealed.

The exact channel generates −2 through +2 hydrogen transfers and zero through two water losses for proton/deprotonation and retained-adduct carriers. Ion validity checks composition and precursor m/z. The C/S/Cl/Br envelope is fixed and the unmaterialized isotope tail remains missing mass. Normalize fragment emissions conditional on signed charge, elemental adduct delta, precursor m/z and CE statistics. Peak tokens enter only the discrimination channel and the candidate-blind observation noise model. Canonical V4 peak features feed a per-peak noise gate, with Gaussian in-window density and the uniform-background log range log(precursor m/z + 2). The bounded residual scores positive unexplained TIC using intensity-centered affinity within each physical scan. An entirely unexplained scan produces zero residual score. The atom map projects missing minus matched predicted mass through fragment membership. Train truth log-density, same-formula ranking and a 1.5-weight matched wrong-spectrum variance penalty with a separate term on residual evidence.

Profile 20 warm updates at B=8, K=4 with compact wrong views and power-of-two padded geometry. For ~350–500 live atoms and ~1,500 peaks over the two views, four d=256 encoder blocks cost approximately 35–43 GFLOP per update including backward, before attention and downstream heads. The matmul floor at 30–90 TFLOP/s is .4–1.4 ms. With ~2,100 live fragments, the 30-item lattice admits up to ~63,000 monoisotopic probes plus up to 40 fixed isotope sticks per item. The reverse centroid index avoids materializing the dense isotope product. Estimate 35–120 ms warm wall per update, 3–6 GiB host anon including two trainers' compiled graphs and signed inputs, and 2–5 GiB peak allocator reserve. Declare a 7G host and 6 GiB VRAM profile with a 12 minute compile-inclusive limit. Choose fit and held replay declarations after measuring the profile and compilation.
