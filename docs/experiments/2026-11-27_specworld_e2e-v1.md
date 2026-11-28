---
date: 2026-11-27
line: specworld
arm: e2e-v1
status: planned
result: unknown
topics:
  - architecture
  - neural-ranker
  - forward-model
  - c3-absent-truth
  - shortcut-leakage
  - kaggle-serving
  - speed
---

## 2026-11-27: SpecWorld Unified End-to-End Integration (`e2e-v1`)

### Question & Prior Evidence (`records find specworld`)
Prior isolated SpecWorld component fits on `main` (`fd686ffe`):
- `2026-11-27_specworld_core-v1.md`: isolated Module 1 (`MolTrunk` + `SpecAnalogTrunk` without analogs or physics/judge gradients) recovered `65/111` legacy K128-pruned W1 truths but failed SwapGuard (`table_perm .11077`, `rho .75165`).
- `2026-11-27_specworld_physics-v1.md`: isolated Module 2 adapter failed SwapGuard (`perm .12866`, `rho .34403`), though unexplained-TIC residual lifted `NP500-table +.02864`.
- `2026-11-27_specworld_judge-v1.md`: isolated Module 3 (`ComplexJudge`) running on frozen isolated physics adapter.

**Hypothesis:** Uniting Modules 1 (`MolTrunk` + `SpecAnalogTrunk` with leave-self-out top-L analogs + radius dropout), 2 (`HybridFragPhysics` exact 2-cut/isotope + continuous unexplained-TIC residual), 3 (`ComplexJudge` joint `{C_DB U C_Gen}` + exact WL antisymmetric `IsoDiff` + 30% truth-deletion `p_absent` + AF3-style `pred_tanimoto`), and pluggable Module 4 (`EditorProtocol` / `NoOpEditor` fallback) inside ONE shared `~8.4M`-param (Modules 1-3) end-to-end forward/backward graph (`src/casmi/specworld/{data,model}.py`) with unified wrong-spectrum SwapGuard supervision will:
1. Share clean, zero-RDKit V4 graph/fragment/WL/analog collation across all SpecWorld modules and scripts;
2. Propagate physics + judge + retrieval + SwapGuard gradients jointly through `MolTrunk` and `SpecAnalogTrunk`;
3. Run single-model T4-FP16 inference in `< 5 min` for 400 queries (vs `active-v7` `~4 hours`) with `0` NaNs and `< 4 GiB` VRAM;
4. Provide an exact replacement benchmark (`scripts/specworld/eval_replace.py`) against `active-v7` on `W1 disjoint_1713`, `NP500` (`right`, `heavy`, `table_perm <= 0.095`, `median_rho <= 0.15`), and `H1-154` (with `H2` strictly blocked by `check_unsealed`).

### Pre-Run Compute Minimum & Profile Plan
- Model size (Modules 1+2+3+fidelity, `d_model=256`): `8,413,993` parameters (`mol_trunk 3.21M`, `spec_trunk 3.31M`, `physics 0.08M`, `judge 1.78M`, `fidelity_head 0.03M`).
- Profile step (`scripts/specworld/train_joint.py profile`): `B=8, K=16 (15 rivals), max_scans=3, max_peaks=64`, `5` warm + `20` timed steps on 5090 BF16 (`mlq` Priority 2, `--memory 6G --vram 5G --cpus 4 --time-limit 4m`).
  - Analytic compute floor: ~15-35 GFLOP/update (real + wrong views, forward + backward) -> `< 0.5 ms` pure TensorCore floor; with ragged Python/scatter ops + physics searchsorted + WL collation prefetch, target `< 80-150 ms/step`, `peak VRAM < 4 GiB`, `peak anon < 4 GiB`.
- Single-model T4-FP16 serving benchmark (`eval_replace.py --t4-bench`, 100q `np500-table` 64 cands/bag = 6,400 rows, FP16 with flash/cudnn SDP disabled): predicted `< 6 s` on 5090 -> `< 5 min` extrapolated for 400 queries on 1x T4, `0` NaNs, `< 3 GiB` VRAM.
- **Embargoes:** Signed V4 zero-exposure corpus only; zero NIST, zero `pc_sids`, zero third-party weights; `H2` (`data/splits/h2_frozen_20261127/`) strictly sealed.
