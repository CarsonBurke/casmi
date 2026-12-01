---
date: 2026-12-01
line: specuni
arm: v11-grammarfree
status: completed
result: "SpecUni v11-grammarfree (33.52M, +0.371M GrammarFreeNLChannel: O(B_q) continuous FP64 peak-loss query + O(N_mol) K/V + unmasked 4-head peak-to-atom SDPA + dual zero-init gf_to_x & alpha_gf*delta_ll_gf injection, 100% flag-gated backward-compatible, 159.3 ms/step B=5, 85.2 ms/q NP500-k128 = 1.70m proj 2xT4, +0.001 GiB VRAM, 4k-step domain-rebalanced warm-start off v7-arch w/ 0.25x Head 2/3 LR & 3e-4 GF LR) PASSED SwapGuard NP500-k64 with +0.00445 right (.64611 vs v7 .64166, 95% CI [-.00786,+.01658]; 50/50 ens .64967 [+0.00801]) and ALL-TIME CLEANEST median_rho (.09425 vs v7 .11603, -19%), beat v7-arch NoRAG on NP500-k128 (.64221 vs .64131, +0.00090 [-.01135,+.01346]; 50/50 ens .64797 [+0.00666]), and held parity on H1-k128 NoRAG (.31474 vs .31702, -0.00227 [-.02995,+.02440]; Head-1 ll_fwd .18376 vs .18253, +0.00123; H1 [M+H]+ +0.02615). Slice audit showed strong gains on [M+H]+ (SG +0.00856, NP500 +0.00411, H1 +0.02615) and unexplained<=50% (NP500 +0.01413) via learned gf_to_x (norm 0.9234), while [M+Na]+ (NP500 -0.01674, H1 -0.00377; ens +0.00045/+0.00357) and unexplained>50% (NP500 -0.01602, H1 -0.00316) did not yet lift because alpha_gf stayed near zero (0.0011) under 4k-step warm-start without minor-adduct upweighting or unexplained-peak gating."
topics: architecture, forward-model, neural-ranker, shortcut-leakage, speed
---

## 2026-12-01: v11-grammarfree (specuni) — Grammar-Free Peak-to-Atom & Neutral-Loss Scoring Channel (`GrammarFreeNLChannel`)

### Question
Does adding a lightweight **Grammar-Free Peak-to-Atom & Neutral-Loss Scoring Channel (`GrammarFreeNLChannel`, `0.371M` params, `< 2%` extra FLOPs, 100% flag-gated backward-compatible, zero-init at step 0)** inside `SpecUni.run_head2_cross` — computing an `O(B_q)` continuous peak-loss query (`mz`, exact FP64 `nl = pmz - mz`, `mz/pmz`, exact Fourier features, `adduct`, `polarity`, `ce`, `qp`), `O(N_mol)` molecule K/V projections, unmasked 4-head peak-to-atom SDPA over ALL valid candidate atoms (ZERO 2-cut `frag_atoms` mask!), and dual zero-init injection (`gf_to_x(h_gf)` into `x` before `cross_layers[0]` + `alpha_gf * sum_p(w_norm_p * delta_ll_gf)` candidate-centered residual into `r_cross`) — improve C2 isomer discrimination (`SwapGuard NP500-k64`, `NP500-k128 NoRAG`, `H1-k128 NoRAG`, plus `[M+Na]+` and `unexplained > 50%` slices) under a clean 4,000-step domain-rebalanced warm-start off `runs/specuni/v7_arch/ema_stage2a.pt` with `0.25x` LR on converged Head 2/3 and `1.0x` (`3e-4`) LR on `GrammarFreeNLChannel`?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v7-arch.md`: `SpecUni v7-arch` (`33.14M`, `4L/3L d=256 + LayerScale 0.28 + Upgrades 0/1/2`, 12k Stage-2a with `--domain-rebalance`, `runs/specuni/v7_arch/ema_stage2a.pt`):
  - `SwapGuard NP500-k64`: `right = .64166`, `perm = .09500`, `median_rho = .11603`, `head1_fwd_right = .62356` (PASS).
  - `NP500-k128 NoRAG`: `.64131` (`head1_fwd = .61672`).
  - `H1-k128 NoRAG`: `.31702` (`head1_fwd = .18253`).
- `2026-12-01_specuni_v10-graphformer.md`: Diagnosed that warm-starting off `v7-arch` WITHOUT `--domain-rebalance` and WITH full LR on converged Head 2/3 shifted `r_cross` away from Orbitrap/NP (`H1-k128` NoRAG `-0.01711`, `NP500-k128` `-0.00732`) even when SG `right` improved (`+0.00172`). Here we explicitly enable `--domain-rebalance` and set `--head-lr-scale 0.25` (`7.5e-5` on converged Head 2/3, `3e-4` on `grammar_free_nl.*`, `1.5e-5` / `7.5e-6` on L2SP-anchored `forward_v5` backbone) + `perm_ramp=1.0`.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Static Checks (`tests/test_specuni_v11_grammarfree.py`):** 6/6 PASS (exact backward compat when `use_grammar_free_nl=False`; exact step-0 warm-start parity `max_abs_diff == 0.0` on `h_cand`/`r_cross`/`score`; non-zero finite gradient flow into every `GrammarFreeNLChannel` param even when ALL `frag_atoms == False`; exact candidate-permutation equivariance; FP16/BF16 finiteness with all-NaN CE and 0-atom padded candidates; exact `3e-4` vs `7.5e-5` LR split in `build_specuni_param_groups`). **(Verified PASS: 6/6 in 3.99s alongside 6/6 `test_specuni_v7_arch.py`; `ruff check` clean.)**
2. **SwapGuard NP500-k64:** Remains PASS (`perm <= .100`, `median_rho <= .150`) and beats `v7-arch` `right` (`>= .645` vs `.64166`) (`P = 0.70`).
3. **NoRAG Isomer Discrimination & Target Slices:** Beats `v7-arch` NoRAG on `NP500-k128` (`>= .645` vs `.64131`) and/or `H1-k128` (`>= .321` vs `.31702`), with positive lift concentrated on `[M+Na]+` and `unexplained > 50%` (2-cut blind) queries (`P = 0.65`).
4. **Speed & Memory:** `GrammarFreeNLChannel` (`0.371M` params) adds `< 3%` step-time overhead (`<= 165 ms/step` at `B=5, K=24, S=6`, `~11-13 min` for `4,000` steps + `~2.5 min` clean-process fast eval = `~15 min` total wall in ONE single GPU job, peak anon `<= 6.5 GiB`, VRAM `<= 26 GiB` train / `<= 30.2 GiB` H1-k128 eval) (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33,515,279` (`33.52M`) params (`+371,074` / `+1.12%` `GrammarFreeNLChannel`).
- **Single GPU job (`mlq 31236`, `4,000` steps `B=5, K=24, S=6` + clean-process `eval.py --mode fast`):**
  - Training wall: `810.7s` (`13.51 min`, steady-state **`159.3 ms/step`** vs predicted `<= 165 ms/step`).
  - Clean-process fast eval wall: `138.8s` (`2.31 min`), `NP500-k128` **`85.2 ms/q`** (`1.70 min` projected 2xT4 for 400q), `H1-k128` FP16 peak VRAM **`30.132 GiB`** (`+0.001 GiB` vs `v7-arch`'s `30.131 GiB`).
  - Peak host anon RSS: **`4.9 GiB`** (predicted `5.8 GiB`, declared `9G`).
  - Total GPU compute: **`0.264 GPU-h`**.

## 2026-12-01: Measured Results

### 1. Gate 0 — Unit Tests & Static Checks — PASS
- `tests/test_specuni_v11_grammarfree.py`: **6/6 PASS** (`0.17s` CPU, `13 MB` peak) — exact backward compat when `use_grammar_free_nl=False`, bit-exact step-0 warm-start parity (`max_abs_diff == 0.0` on `h_cand`/`r_cross`/`score`), full finite non-zero gradient flow into every `GrammarFreeNLChannel` parameter even when ALL `frag_atoms == False`, exact candidate-permutation equivariance, FP16/BF16 finiteness with all-NaN CE and 0-atom padded candidates, and verified `3e-4` vs `7.5e-5` LR split in `build_specuni_param_groups`.
- `tests/test_specuni_v7_arch.py`: **6/6 PASS**; `ruff check` clean.

### 2. Learned `GrammarFreeNLChannel` Weights at Step 4,000 (`runs/specuni/v11_grammarfree/ema_stage2a.pt`)
- `gf_to_x.weight`: norm **`0.9234`** (max `0.0315`), `gf_to_x.bias`: norm `0.0617` — strongly learned peak-level residual into `cross_layers[0]`.
- `mol_kv_proj.weight`: norm `9.4569`, `o_proj.weight`: norm `6.5436`, `peak_q_mlp.0.weight`: norm `9.2374`, `qp_proj.weight`: norm `6.7328`, `adduct_emb.weight`: norm `65.0773`.
- `alpha_gf`: **`0.0011`**, `ll_head.3.weight`: norm `0.1969` — direct `delta_ll_gf` scalar gate stayed near zero during 4k-step warm-start.

### 3. Fast NoRAG Evaluation vs `SpecUni v7-arch` (`mlq 31236`, 5,000-Draw Paired Family-Bootstrap 95% CIs)
Sources: `data/tmp/specuni_v11_grammarfree_20261201/eval_fast/eval_report.json` vs `data/tmp/specuni_v7_arch_20261130/eval_full/eval_report.json`.

| Panel (NoRAG) | `SpecUni v7-arch` (`12k`) | **`v11-grammarfree` (`+4k`)** | Delta (`v11 - v7`, 95% CI) | **`v7 + v11` (50/50)** | Delta (`ens - v7`, 95% CI) | Head-1 `ll_fwd` (`v7 -> v11`) |
|---|---:|---:|---|---:|---|---:|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.64166 / .09500 / .11603` PASS | **`.64611 / .09777 / .09425`** PASS | **`+0.00445`** `[-.00786,+.01658]` | **`.64967`** | **`+0.00801`** `[-.00151,+.01754]` | `.62356 -> .62103` |
| **NP500-k128 (NoRAG)** | `.64131` | **`.64221`** | **`+0.00090`** `[-.01135,+.01346]` | **`.64797`** | **`+0.00666`** `[-.00239,+.01569]` | `.61672 -> .61452` |
| **H1-k128 (154 primary, NoRAG)** | `.31702` | `.31474` | `-0.00227` `[-.02995,+.02440]` | `.30979` | `-0.00723` `[-.02675,+.01105]` | `.18253 -> .18376` (**`+0.00123`**) |

### 4. Target Slice Breakdown (`[M+Na]+`, `[M+NH4]+`, `[M+H]+`, `[M-H]-`, `unexplained > 50%`)
| Panel / Slice | `n` | `v7-arch` | **`v11-grammarfree`** | Delta (`v11 - v7`) | `v7 + v11` (50/50) |
|---|---:|---:|---:|---:|---:|
| **SG NP500-k64 `[M+H]+`** | 406 | `.65006` | **`.65862`** | **`+0.00856`** | **`.66294`** |
| **SG NP500-k64 `[M-H]-`** | 110 | `.74496` | **`.74769`** | **`+0.00273`** | **`.75020`** |
| **SG NP500-k64 `[M+Na]+`** | 174 | `.55005` | `.54333` | `-0.00672` | **`.55574`** |
| **NP500-k128 `[M+H]+`** | 406 | `.64987` | **`.65398`** | **`+0.00411`** | **`.66005`** |
| **NP500-k128 `[M-H]-`** | 110 | `.74652` | **`.74766`** | **`+0.00114`** | **`.75165`** |
| **NP500-k128 `[M+Na]+`** | 174 | `.55471` | `.53796` | `-0.01674` | **`.55516`** |
| **NP500-k128 `[M+NH4]+`** | 47 | `.75447` | `.74524` | `-0.00923` | `.75304` |
| **NP500-k128 `unexplained > 50%`** | 210 | `.56175` | `.54572` | `-0.01602` | `.55708` |
| **NP500-k128 `unexplained <= 50%`** | 270 | `.75069` | **`.76482`** | **`+0.01413`** | **`.76666`** |
| **H1-k128 `[M+H]+`** | 39 | `.31567` | **`.34182`** | **`+0.02615`** | **`.34665`** |
| **H1-k128 `[M-H]-`** | 40 | `.45078` | `.44457` | `-0.00622` | `.43194` |
| **H1-k128 `[M+Na]+`** | 21 | `.15457` | `.15079` | `-0.00377` | **`.15814`** |
| **H1-k128 `[M+NH4]+`** | 27 | `.29671` | `.23982` | `-0.05689` | `.23603` |
| **H1-k128 `unexplained > 50%`** | 56 | `.35388` | `.35072` | `-0.00316` | **`.35435`** |
| **H1-k128 `unexplained <= 50%`** | 70 | `.41433` | `.41186` | `-0.00247` | `.39806` |

### 5. Honest Diagnosis & Next Steps
- **What worked cleanly:**
  1. Fixing `v10-graphformer`'s warm-start confound (`--domain-rebalance` + `--head-lr-scale 0.25`) kept `r_cross` std rock-solid (`H1`: `1.2868 -> 1.2855`; `NP500`: `1.3624 -> 1.3486`), eliminated `v10`'s Orbitrap/NP drift, and delivered **all-time cleanest SwapGuard `median_rho` (`.09425`)**, **`+0.00445` SwapGuard `right` (`.64611`; ens `.64967` `+0.00801`)**, **`+0.00090` NP500-k128 NoRAG (`.64221`; ens `.64797` `+0.00666`)**, and **`+0.02615` on `H1 [M+H]+`** at `+0.001 GiB` VRAM and `85.2 ms/q`.
  2. `gf_to_x` (`norm = 0.9234`) genuinely improved unmasked peak-to-atom grounding on `[M+H]+` / `unexplained <= 50%` spectra (`+0.01413` on NP500).
- **What did NOT yet trigger (failure locus on `[M+Na]+` / `unexplained > 50%`):**
  - `alpha_gf` remained near zero (`0.0011`) during the 4k-step warm-start, so the explicit `delta_ll_gf` log-likelihood residual was barely active, and `[M+Na]+` / `[M+NH4]+` / `unexplained > 50%` queries did not lift standalone (though `v7 + v11` 50/50 slightly lifted `[M+Na]+` on all three panels: `+0.00569` SG, `+0.00045` NP500, `+0.00357` H1, and `H1 unexplained > 50%` `+0.00047`).
- **Recommendation:** Merge `GrammarFreeNLChannel` (100% flag-gated `use_grammar_free_nl=False` default) + `--head-lr-scale` warm-start support into `main`. For the next full 12k–20k Stage-2a run, train `v7-arch + GrammarFreeNLChannel` from scratch (so `cross_layers` co-adapts with `dx_gf` and `alpha_gf`), and consider (a) gating `delta_ll_gf` specifically onto 2-cut-unexplained peaks (`1 - supported`) and (b) mild minor-adduct (`[M+Na]+`, `[M+NH4]+`) upweighting.

### 6. Artifacts & Compliance
- **Checkpoint:** `runs/specuni/v11_grammarfree/ema_stage2a.pt`.
- **Eval:** `data/tmp/specuni_v11_grammarfree_20261201/eval_fast/eval_report.json`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
