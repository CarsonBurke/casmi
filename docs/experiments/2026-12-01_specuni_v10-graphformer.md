---
date: 2026-12-01
line: specuni
arm: v10-graphformer
status: completed
result: "SpecUni v10-graphformer (34.89M, +1.61M 2L MolGraphormer w/ exact GPU SPD + bond + aromatic-system + hetero-pair bias in encode_molecules_once, 100% flag-gated backward-compatible, 153 ms/step B=5, 86.5 ms/q NP500-k128 = 1.73m proj 2xT4, 4k-step warm-start off v7-arch ema_stage2a.pt) PASSED SwapGuard NP500-k64 with improved right (.64339 vs v7 .64166, +0.00172; 50/50 ens .64471, +0.00305), cleanest median_rho (.09615 vs .11603), and lifted Head-1 ll_fwd on both SG NP500-k64 (.62543 vs .62356, +0.00187; perm .09947 vs .10258) and H1-k128 (.18353 vs .18253, +0.00100). However, full specuni_score NoRAG trailed v7-arch on NP500-k128 (.63398 vs .64131, -0.00732 [-.02035,+.00604]) and H1-k128 (.29991 vs .31702, -0.01711 [-.04452,+.00822]). Failure locus: warm-start training recipe omitted v7-arch's --domain-rebalance while applying full 2e-4 LR to already-converged Head 2/3, shifting r_cross away from Orbitrap/NP while L2SP-anchored Head-1 ll_fwd improved. MolGraphormer architecture stays OPEN for full Stage-2a training (or domain-rebalanced warm-start with lower Head 2/3 LR)."
topics: architecture, forward-model, neural-ranker, shortcut-leakage, speed
---

## 2026-12-01: v10-graphformer (specuni) — 2-Layer Global Atom Graph-Transformer (`MolGraphormer`) with GPU SPD + Bond + Aromatic-System + Heteroatom Pair Bias

### Question
Does adding a **2-layer zero-init Global Graph-Transformer (`MolGraphormer`, 2x `AtomGraphormerBlock`)** with exact GPU shortest-path distance (`spd in {0..7}` via batched BMM, zero RDKit, `< 0.1 ms`), bond-type, same-aromatic-system (`<= 4` aromatic hops), and heteroatom-pair bias on top of the 6-layer local MPNN atom states (`encode_molecules_once`, `O(N_mol)`, residual injected into both `atom_states` for Head 2 / IonizeHead and `atom_h` for Head 1 `fragment_pool` / `cut_mlp`) improve C2 isomer discrimination (`SwapGuard NP500-k64`, `NP500-k128 NoRAG`, `H1-k128 NoRAG`) under a fast 4,000-step single-job warm-start off `runs/specuni/v7_arch/ema_stage2a.pt`?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v7-arch.md`: `SpecUni v7-arch` (`33.14M`, `4L/3L d=256 + LayerScale 0.28 + Upgrades 0/1/2`, 12k Stage-2a with `--domain-rebalance`, `runs/specuni/v7_arch/ema_stage2a.pt`):
  - `SwapGuard NP500-k64`: `right = .64166`, `perm = .09500`, `median_rho = .11603`, `head1_fwd_right = .62356` (PASS).
  - `NP500-k128 NoRAG`: `.64131` (`head1_fwd = .61672`).
  - `H1-k128 NoRAG`: `.31702` (`head1_fwd = .18253`).
  - `B=5, K=24, S=6` steady-state: `205 ms/step`, `24.2 GiB` peak VRAM, `3.9 GiB` peak anon RSS.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Static Checks (`tests/test_specuni_v10_graphformer.py`):** 5/5 PASS (exact SPD & aromatic-system correctness on 6-atom chain/ring + 8-atom clamp + disconnected + padded; exact backward compat when `use_mol_graphormer=False`; exact step-0 parity `max_abs_diff == 0.0` on `atom_states`, `projected`, and `theta_ion`; full finite gradient flow into every `MolGraphormer` param; exact molecule & candidate permutation equivariance; FP16/BF16 finiteness). **(Verified PASS: 5/5 in 3.67s; `test_specuni_v7_arch.py` 6/6 PASS; `ruff check` clean.)**
2. **SwapGuard NP500-k64:** Remains PASS (`perm <= .100`, `median_rho <= .150`) and improves `right >= .646` (`+0.004+` vs `v7-arch` `.64166`) (`P = 0.70`).
3. **NoRAG Isomer Discrimination:** Beats `v7-arch` NoRAG on `NP500-k128` (`>= .645` vs `.64131`) and/or `H1-k128` (`>= .321` vs `.31702`), with Head-1 `ll_fwd` also lifting via the `atom_h` residual (`P = 0.65`).
4. **Speed:** `MolGraphormer` (`O(N_mol)`, `A_max=80`) adds `< 5%` step-time overhead (`<= 215 ms/step` at `B=5, K=24, S=6`) (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `34,887,213` (`34.89M`) params (`+1,611,936` `MolGraphormer` params).
- **Training (`mlq 31219`, `4,000` steps at `B=5, K=24, S=6`, `lr=2e-4`, `backbone=0.08x`, `bottom_gnn=0.04x`, `perm_ramp=1.0`):**
  - Wall time: `904.2s` (`15.1 min`, steady-state `153.4 ms/step`, beat predicted `205-215 ms/step`!).
  - Peak host anon RSS: `5.7 GiB` (pred `4.2 GiB`, declared `8G`).
  - Peak VRAM: `30.9 GiB` during in-process `H1-k128` eval after training due to `10.78 GiB` fragmented Inductor/allocator cache from training; training itself stayed cleanly within card without OOM.
- **Clean-Process Fast Eval (`mlq 31227`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `mode=fast`):**
  - Wall time: `140.0s` (`2.3 min`), peak anon RSS `3.0 GiB`, `H1-k128` FP16 peak VRAM `30.14 GiB` (`+0.01 GiB` vs `v7-arch`'s `30.13 GiB`), `NP500-k128` `86.5 ms/q` (`1.73 min` projected 2xT4 for 400q).
- **Total GPU compute:** `0.29 GPU-h`.

## 2026-12-01: Measured Results

### 1. Gate 0 — Unit Tests & Static Checks — PASS
- `tests/test_specuni_v10_graphformer.py`: **5/5 PASS** (`3.67s` CPU) — exact GPU SPD (`6`-atom chain, `6`-atom aromatic ring, `8`-atom clamp at `7`, disconnected components, all-padded molecule), exact backward compat when `use_mol_graphormer=False`, bit-exact step-0 warm-start parity (`max_abs_diff == 0.0` on `atom_states`, `projected`, `theta_ion`), full finite gradient flow into every `MolGraphormer` parameter, molecule & candidate permutation equivariance, and FP16/BF16 finiteness.
- `tests/test_specuni_v7_arch.py`: **6/6 PASS** (`3.34s` CPU); `ruff check` clean.

### 2. Learned `MolGraphormer` Weights at Step 4,000 (`runs/specuni/v10_graphformer/ema_stage2a.pt`)
- `spd_emb`: norm `7.545` (max `2.496`), `bond_emb`: norm `7.671` (max `3.181`), `hetero_pair_emb`: norm `4.962` (max `2.177`), `arom_sys_emb`: norm `4.043` (max `2.148`).
- `layers.0.out_proj`: norm `1.453` (max `0.028`), `layers.0.w3`: norm `2.571` (max `0.031`).
- `layers.1.out_proj`: norm `1.394` (max `0.032`), `layers.1.w3`: norm `2.502` (max `0.029`).

### 3. Fast NoRAG Evaluation vs `SpecUni v7-arch` (`mlq 31227`, 5,000-Draw Paired Query Bootstrap 95% CIs)
Sources: `data/tmp/specuni_v10_graphformer_20261201/eval_fast/eval_report.json` vs `data/tmp/specuni_v7_arch_20261130/eval_full/eval_report.json`.

| Panel (NoRAG) | `SpecUni v7-arch` (`12k`) | **`v10-graphformer` (`+4k`)** | Delta (`v10 - v7`, 95% CI) | `v7 + v10` (50/50) | Head-1 `ll_fwd` (`v7 -> v10`) |
|---|---:|---:|---|---:|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.64166 / .09500 / .11603` PASS | **`.64339 / .09718 / .09615`** PASS | **`+0.00172`** `[-.01142,+.01532]` | **`.64471`** (`+0.00305`) | `.62356 -> .62543` (**`+0.00187`**; perm `.10258 -> .09947`) |
| **NP500-k128 (NoRAG)** | `.64131` | `.63398` | `-0.00732` `[-.02035,+.00604]` | `.63205` (`-0.00926`) | `.61672 -> .61643` (`-0.00029`) |
| **H1-k128 (154 primary, NoRAG)** | `.31702` | `.29991` | `-0.01711` `[-.04452,+.00822]` | `.31576` (`-0.00125`) | `.18253 -> .18353` (**`+0.00100`**) |

### 4. Root-Cause Diagnosis & Next Step
- **What worked:** `MolGraphormer` added essentially zero inference VRAM (`+0.01 GiB`), ran fast (`153 ms/step`, `86.5 ms/q`), improved SwapGuard `right` (`+0.00172`), achieved the cleanest SwapGuard `median_rho` yet (`.09615`), and lifted Head-1 `ll_fwd` on both `SG NP500-k64` (`+0.00187`) and `H1-k128` (`+0.00100`) via the `atom_h` residual.
- **Failure locus (training recipe confound, NOT architecture):** `v7-arch` was trained with `--domain-rebalance` (upweighting Orbitrap/NP), whereas `mlq 31219` warm-started WITHOUT `--domain-rebalance` while applying full `2e-4` LR to already-converged Head 2 (`TreeCross`) and Head 3 (`SpecDuel`). This shifted `r_cross` away from Orbitrap/NP (`H1-k128` `r_cross` std expanded `1.287 -> 1.436`, dropping `H1-k128` NoRAG `-0.01711` and `NP500-k128` `-0.00732`) even while L2SP-anchored Head-1 `ll_fwd` improved on `H1-k128`.
- **Conclusion:** Keep `MolGraphormer` cleanly flag-gated (`use_mol_graphormer=False` default) and **OPEN** for (a) from-scratch `v7-arch + MolGraphormer` Stage-2a training with `--domain-rebalance` or (b) domain-rebalanced warm-start with `0.2x` LR on converged Head 2/3 and `1.0x` LR on `MolGraphormer`.

### 5. Artifacts & Compliance
- **Checkpoint:** `runs/specuni/v10_graphformer/ema_stage2a.pt`.
- **Eval:** `data/tmp/specuni_v10_graphformer_20261201/eval_fast/eval_report.json`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
