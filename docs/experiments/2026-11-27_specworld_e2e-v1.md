---
date: 2026-11-27
line: specworld
arm: e2e-v1
status: completed
result: "Unified SpecWorld e2e integration + 0-NaN SM75 T4-FP16 serving (< 1 min for 400q at 1.14 GiB VRAM, ~250x faster than active-v7) verified. Pre-physics-v3 joint fits (v1 8k, v2b 6k): v2b passes SwapGuard median_rho (.1048 <= .15, down from .2282) while table_perm (.1058) and right-spectrum ranking (NP500 .2897, H1 .0328, W1 disj .0296, C3 joint .1728) remain blocked by pre-v3 HybridFragPhysics peak-hit sparsity (1.4–2.6%) and unwired analog atom states."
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

### 2026-11-27: Profile, Joint Fits (`v1` & `v2b`), Red-Team Audit, & T4-FP16 Serving Results

#### 1. GPU Profile & Memory Engineering
- **Profile (`mlq 28060`):** `7.53 s` wall, `median_gpu_ms = 53.99 ms/step`, `mean_wait_ms = 0.48 ms/step`, `2.46 GB` anon peak, `8.71 GiB` VRAM.
- **Unbounded fragment-cell spike diagnosis & fix:** An un-bounded `B=8` run (`mlq 28063`) spiked to `18.0 GiB` VRAM on heavy cyclic bags and `26.3 GiB` OOM during `batch_bags=4` eval (`mlq 28083`). Adding dynamic `max_frag_cells=65536` batch splitting (zero fragment truncation) + `cache_size=4096` cut training VRAM **6.3x** to **`2.86 GiB`** (`2.53 GB` anon peak in `mlq 28082`, 8k steps in `459.4 s`), and adding bit-exact `K`-chunked inference (`SpecWorld.score_bag_chunked`, `max_frag_cells=32768`) cut eval/serving VRAM **23x** to **`1.14 GiB`** (`mlq 28120`, `28167`).

#### 2. Red-Team Audit (`2de806a7`) & `v1 -> v2b` Fixes
A read-only red-team audit of `v1` caught and fixed 5 critical issues prior to `v2b`:
1. **`wrong_spec` SwapGuard analog shortcut (`data.py`):** `v1` passed `analog_index=None` on `wrong_spec` while `spec` had analogs; fixed to symmetric multi-scan analog collation on both `spec` and `wrong_spec`.
2. **`ComplexJudge` `stage_a` SwapGuard gap (`judge.py`, `model.py`):** `v1` penalized only `diff_matrix` diluted ~6x by empty `wrong_valid` slots; fixed with uniform-KL anti-prior on active `perm.spec_logits`, active-only `diff_matrix`, `_swap_rank_covariance`, and `_isodiff_ranking_loss`.
3. **63.3% singleton V4 bags & 16.9% SwapGuard coverage (`data.py`):** Added same-formula rival fallback (`88,473 -> 169,749` multi-rival owners), `min_rivals=1`, cross-query wrong-spectrum fallback (~100% live SwapGuard coverage), stratified multi-scan `(adduct, CE)` selection, and multiples-of-64 fragment padding.
4. **SM75 T4 FP16 NaN root cause (`physics.py`, `trunk.py`, `judge.py`):** `eval-v1` T4-FP16 benchmark (`28120`) caught **`1,495 / 4,912` NaNs** (30.4%) in FP16 while BF16 had `0` NaNs across 415k+ rows. Root cause: under `autocast(float16)`, `torch.matmul` (`@`) silently downcasts `.float()` operands to FP16, overflowing `atom_mass = frag_mass @ incidence` (`~500 Da x 300 frags > 65,504` -> `+inf` -> `cos(+inf) = NaN`). Wrapping fragment/atom matmuls in `torch.amp.autocast(enabled=False)` plus `safe_mask`/`safe_peak` SDPA guards eliminated **100% of FP16 NaNs (`1,495 -> 0`)**.
5. **Truth-Deletion C3 evaluation parity (`eval_replace.py`):** Fixed `eval_np500_truth_deletion_c3` to measure pre-editor `p_absent` AUROC strictly on `C_DB` only (480 DB-present bags, removing 197/1000 inverted labels), select DB top-48 via non-oracle Module 1 `retrieve`, strip ion charge from neutral formulas, and use exact average tie-breaking.

#### 3. Head-to-Head Full Replacement Benchmark (`v1` `28120` vs `v2b-s6k` `28167` vs `Forward-v4.0`)

| Metric / Gate | `SpecWorld e2e-v1` (8k, pre-fix) | `SpecWorld e2e-v2b` (6k EMA, post-fix) | `Forward-v4.0` / Target |
|---|---:|---:|---:|
| `np500-table` `ret` MRR@25 (`R@48`) | .12963 (.820) | **.13588 (.856)** | — |
| `np500-table` `phys` / `judge` MRR@25 | .26999 / .28357 | .26928 / **.28971** | .5968 / >= .60 |
| `np500-table` heavy `>=550 Da` (`judge`) | .46895 | .45665 | — |
| SwapGuard `table_perm` MRR@25 (`<= .095`) | .10307 (FAIL) | .10578 (FAIL) | <= .095 |
| SwapGuard `median_rho` (`<= .15`) | .22822 (FAIL) | **.10478 (PASS)** | <= .15 |
| `h1-k128` `judge` MRR@25 (heavy `>=550 Da`) | .02945 (.00680) | **.03275 (.03381)** | .2162 |
| `w1` `disjoint_1713` `phys` / `judge` MRR@25 | .02754 / .03078 | **.02943** / .02959 | .3152 (fwd) / .6379 (`active-v7`) |
| `w1` `strict_2736` `phys` / `judge` MRR@25 | .02833 / .03107 | **.02897** / .02945 | .3105 (fwd) |
| `NP500` C3 within-pool Top-1 / MRR | .10169 / .31393 | **.12994 / .32324** | — |
| `NP500` C3 joint `{C_DB U C_Gen}` Top-1 / MRR@25 | .02260 / .14617 | **.03955 / .17275** | — |
| `NP500` PP generative-decoy FP rate (lower better) | .82440 | **.79762** | — |
| `NP500` pre-editor `C_DB` `p_absent` AUROC | .50788 | .43188 | > .80 |
| **Single-model T4-FP16** (`100q` `np500-table`, live analogs + padded cand, flash/cudnn off) | `1.86 min` / `1.10 GiB` / **`1,495 NaNs` (FAIL)** | **`0.96 min` / `1.14 GiB` / `0 NaNs` (PASS)** | `< 5 min` / `0 NaNs` (`active-v7` ~4h) |
| T4-FP16 vs BF16 max abs logit error | .08091 | **.05805** | < .10 |

#### 4. Verdict & Next Lever
- **Serving & SwapGuard architecture proven:** One unified SpecWorld complex runs 400 queries in **`0.96 min` extrapolated on 1x T4** (`1.14 GiB` VRAM, **`0` FP16 NaNs**, **~250x faster** than `active-v7`), and `v2b` is the first joint SpecWorld checkpoint to pass the **`median_rho <= 0.15`** SwapGuard gate (`.10478` vs `.228–.752` across earlier SpecWorld arms).
- **Not yet ready to replace `active-v7`:** Both `v1` and `v2b` ran on pre-`physics-v3` `HybridFragPhysics`, where `peak_hit_prob` summed to only `1.4–2.6%` (`ll_2cut = -9.6..-10.9`, matching isolated `physics-v1`'s `.029` W1 / `.020` H1). Now that `physics-v3` (cut chemistry + calibrated fragment cascade: `NP500 .5126`, `W1 .1729`, `H1 .1186`, `perm .0861 PASS`) and `EditorProtocol` have been merged into `specworld-e2e`, the next joint fit (`e2e-v3`, multi-epoch on `physics-v3` + wired `analog_h_atom` from `data/corpus/structures.parquet`) directly targets closing the remaining replacement gap.
- `H2` remained strictly sealed throughout (`check_unsealed` enforced on every path).
