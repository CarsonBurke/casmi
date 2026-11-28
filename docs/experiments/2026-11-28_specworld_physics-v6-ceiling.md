---
date: 2026-11-28
line: specworld
arm: physics-v6-ceiling
status: running
result: unknown
topics: forward-model, architecture, formula-adduct, eval-protocol
code: scripts/specworld/lattice_ceiling.py, src/casmi/specworld/lattice_geometry.py
scratch: data/tmp/specworld_physics_v6_ceiling_20261128
---

## 2026-11-28: Geometry-only product-ion coverage

Predict that a full subformula lattice gains product-ion TIC over the two-cut and Forward-v4.0 cascade support, especially on sodium and precursor neutral masses ≥550 Da. Prior [fragmentation autopsy](2026-11-27_specworld_physics-v5.md) results concern ranked likelihood and the [shared-lattice proposal](../ideas/shared-lattice-forward.md) cites selected misses. This audit measures geometry over the full W1 disjoint (1,713 queries, 4,282 acquisitions), NP500 K128 (500, 3,569) and H1 K128 (154, 1,997) rosters. It uses no model scores for support selection. H2 remains sealed.

The treatment uses uncapped lattice composition support, with default (de)protonation, intact retained carrier, bare charge, partial retained carrier states and the strict precursor H bound of the model. A three-H transfer sensitivity is read from the same sparse matching edges. The cut arms can reach formulas beyond the strict H bound. Their narrower carrier table means the overall gain changes both carrier and neutral-formula support. A same-carrier sensitivity isolates the neutral-box expansion against the cascade, up to the strict H bound. The controls use the native truth 0–2-cut rows and the whole archived 0–3-cut cascade formula table with the native ±3 H, up to two water losses, and proton/retained-carrier columns. The cascade head changes logits over that existing support. All three paths use fixed natural isotope centroids and one 30 ppm / 3 mDa window. The primary denominator is finite positive raw linear TIC below the precursor window. Score the signed retained peaks as a secondary measure and shift all observed product m/z down 0.5 Da for a lattice-only mass-defect control. Mean over scans within query, then equally over queries. Sodium selects actual `[M+Na]+` acquisitions. Pair the three arms on queries with an available signed truth graph, using the union over metric-key-equivalent drawings. Report the uncapped lattice separately on all supported acquisitions even if no truth drawing was nominated. Retain formula-cluster paired 95% intervals for each coverage gain.

The read touches 9,848 named acquisitions and at most 2,367 truth query records plus equivalent drawings. The unexpanded neutral heavy lattice has 1,457,489 combinations summed across query formulas, at most 23,936 in one, versus 5,861,816 if rebuilt per acquisition before accounting for adducts. A bounded shared formula cache and residue search avoid multiplying the candidate work by the 1.41M held candidate–scan instances. Forecast 140–360 CPU-s including first Numba compilation, with a 20 CPU-s floor for signed geometry and raw peak reads and a memory floor of the imported code, immutable mmap slices and a single heavy index (~0.5 GiB anon). Forecast 0.8–1.6 GiB anon. Use a 2.5G cap, two CPU slots, a 420 s cap, and `cpujob` only. No GPU compute.
