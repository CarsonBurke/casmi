---
date: 2026-11-28
line: specworld
arm: physics-v6-ceiling
status: completed
result: "Uncapped lattice adds 4.65 pp raw product TIC on W1 disjoint [4.14, 5.19], 9.33 pp on NP500 [8.00, 10.69] and 6.17 pp on H1 [4.85, 7.71] over the native cascade. NP500 sodium and ≥550 Da gain 14.01 and 13.94 pp."
topics: forward-model, architecture, formula-adduct, eval-protocol
code: scripts/specworld/lattice_ceiling.py, src/casmi/specworld/lattice_geometry.py
scratch: data/tmp/specworld_physics_v6_ceiling_20261128
---

## 2026-11-28: Geometry-only product-ion coverage

Predict that a full subformula lattice gains product-ion TIC over the two-cut and Forward-v4.0 cascade support, especially on sodium and precursor neutral masses ≥550 Da. Prior [fragmentation autopsy](2026-11-27_specworld_physics-v5.md) results concern ranked likelihood and the [shared-lattice proposal](../ideas/shared-lattice-forward.md) cites selected misses. This audit measures geometry over the full W1 disjoint (1,713 queries, 4,282 acquisitions), NP500 K128 (500, 3,569) and H1 K128 (154, 1,997) rosters. It uses no model scores for support selection. H2 remains sealed.

The treatment uses uncapped lattice composition support, with default (de)protonation, intact retained carrier, bare charge, partial retained carrier states and the strict precursor H bound of the model. A three-H transfer sensitivity is read from the same sparse matching edges. The cut arms can reach formulas beyond the strict H bound. Their narrower carrier table means the overall gain changes both carrier and neutral-formula support. A same-carrier sensitivity isolates the neutral-box expansion against the cascade, up to the strict H bound. The controls use the native truth 0–2-cut rows and the whole archived 0–3-cut cascade formula table with the native ±3 H, up to two water losses, and proton/retained-carrier columns. The cascade head changes logits over that existing support. All three paths use fixed natural isotope centroids and one 30 ppm / 3 mDa window. The primary denominator is finite positive raw linear TIC below the precursor window. Score the signed retained peaks as a secondary measure and shift all observed product m/z down 0.5 Da for a lattice-only mass-defect control. Mean over scans within query, then equally over queries. Sodium selects actual `[M+Na]+` acquisitions. Pair the three arms on queries with an available signed truth graph, using the union over metric-key-equivalent drawings. Report the uncapped lattice separately on all supported acquisitions even if no truth drawing was nominated. Retain formula-cluster paired 95% intervals for each coverage gain.

The read touches 9,848 named acquisitions and at most 2,367 truth query records plus equivalent drawings. The unexpanded neutral heavy lattice has 1,457,489 combinations summed across query formulas, at most 23,936 in one, versus 5,861,816 if rebuilt per acquisition before accounting for adducts. A bounded shared formula cache and residue search avoid multiplying the candidate work by the 1.41M held candidate–scan instances. Forecast 140–360 CPU-s including first Numba compilation, with a 20 CPU-s floor for signed geometry and raw peak reads and a memory floor of the imported code, immutable mmap slices and a single heavy index (~0.5 GiB anon). Forecast 0.8–1.6 GiB anon. Use a 2.5G cap, two CPU slots, a 420 s cap, and `cpujob` only. No GPU compute.


### 2026-11-28 signed coverage result

CPU job 28498 covered all 9,848 registered acquisitions in 17 s, with 9.79 CPU-s in the measured audit scope and 0.81 GiB anonymous memory. Thirty-nine scans had no positive product TIC under the precursor window. The query counts below use common graph support. The gain intervals cluster by truth formula.

| Panel | Slice | Paired queries | 2-cut TIC | Cascade TIC | Lattice TIC | Lattice − cascade, pp [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W1 disjoint | All | 1,183 | 80.29% | 88.14% | 92.79% | +4.65 [4.14, 5.19] |
| W1 disjoint | Sodium | 164 | 53.13% | 59.17% | 69.76% | +10.59 [7.74, 13.39] |
| W1 disjoint | ≥550 Da | 176 | 79.49% | 87.13% | 95.02% | +7.89 [6.01, 9.88] |
| NP500 K128 | All | 480 | 69.40% | 82.46% | 91.79% | +9.33 [8.00, 10.69] |
| NP500 K128 | Sodium | 162 | 56.35% | 66.32% | 80.33% | +14.01 [11.42, 16.60] |
| NP500 K128 | ≥550 Da | 166 | 66.99% | 78.82% | 92.76% | +13.94 [11.08, 16.87] |
| H1 K128 | All | 126 | 75.92% | 81.08% | 87.25% | +6.17 [4.85, 7.71] |
| H1 K128 | Sodium | 17 | 50.91% | 53.66% | 65.11% | +11.45 [7.33, 15.18] |
| H1 K128 | ≥550 Da | 40 | 69.47% | 76.66% | 87.49% | +10.83 [8.31, 13.72] |


With truth-graph availability unrestricted, the lattice covers 93.05% W1, 90.90% NP500 and 86.17% H1 raw product TIC. The −0.5 Da lattice controls score 3.93%, 4.71% and 14.81% respectively. The heavy H1 null reaches 39.40%, which shows that mass support alone can be permissive on dense boxes. The lattice's extra carrier states contribute at most 0.14 pp of overall paired TIC across panels at these tolerances. The same-carrier lattice therefore accounts for over 97.8% of the overall paired coverage gains. Allowing three additional H on the neutral count bound changes all-query TIC by <0.56 pp overall. On all-query sodium, lattice TIC is 72.29% W1, 79.38% NP500 and 62.28% H1. The remaining sodium TIC can include other ion chemistry or acquisition artifacts. The three-order isotope-centroid approximation and finite measured windows are part of the result's scope.

The held ranking assay tests whether the structure-conditioned likelihood uses the expanded support to separate candidate structures.

[Per-scan tables and report](../../data/tmp/specworld_physics_v6_ceiling_20261128/report.json)
