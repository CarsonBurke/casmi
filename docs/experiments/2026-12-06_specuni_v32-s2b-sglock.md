---
date: 2026-12-06
line: specuni
arm: v32-s2b-sglock
status: completed
result: "NO-GO (FAILS SwapGuard k64/k128 AND regresses W1 Strict vs v32 Stage-1; keep v32 Stage-1 ema_stage2a.pt): 1,500-step SwapGuard-locked unfrozen-Fwd6b Stage-2b (mlq 33463, fwd_perm_weight=1.50, s2_fwd_lr_scale=0.015, L2-SP=3000, bilat_gen=0.45, 7.1m) lifted NP500 0.64363->0.65109 (+0.00746; ll_fwd 0.60844->0.62760, r_cross 0.62416->0.63195) and H1 0.30823->0.31024 (+0.00201; s_duel 0.32798->0.33557, Zero-CE drop 0.00000) and passed T4 FP16 cap120k+ck=24 VRAM (4.034-4.257 GiB, mlq 33465), but FAILED SwapGuard k64 (perm 0.10005 > 0.100, z +0.04794 > 0.020, head1_fwd_perm 0.10719->0.11767), FAILED SwapGuard k128 (perm 0.10046 > 0.100, z -0.07209), and regressed W1 Strict 0.41207->0.40958 (-0.00249; envnp 0.44024->0.41493, -0.02531; H1 ll_fwd 0.21813->0.20315, -0.01498). Confirms that discriminative L_list with detach_fwd_from_list=False injects NP-corpus candidate priors into Forward-v6b even under 3.33x stronger fwd_perm_weight=1.50 + 0.015x LR + L2-SP=3000 + bilat_gen=0.45."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - shortcut-leakage
  - training-recipe
  - kaggle-serving
---

## 2026-12-06: v32-s2b-sglock (specuni) — SwapGuard-Locked Unfrozen `Forward-v6b` Stage-2b (`1,500` steps)

### Prior Findings Checked (`python -m casmi.records find v32`)
- `docs/experiments/2026-12-05_specuni_v32-deepscale.md`:
  - **Control (`v32 Stage 1`, `runs/specuni/v32_deepscale_stage1/ema_stage2a.pt`, commit `ad16a46d6`):** `W1 Strict 0.41207`, `NP500 0.64363` (`ll_fwd 0.60844 / r_cross 0.62416 / s_duel 0.62744`), `H1 0.30823` (`ll_fwd 0.21813 / r_cross 0.22504 / s_duel 0.32798`, `Zero-CE drop 0.00000`), strictly PASSED both `k64` SwapGuard (`right 0.64725`, `perm 0.09849 <= 0.100`, `med_rho 0.08356`, `z +0.00221`, `head1_fwd_perm 0.10719`) and `k128` SwapGuard (`right 0.64292`, `perm 0.09847 <= 0.100`, `med_rho 0.04889`, `z -0.10443`), T4 FP16 `cap120k, ck=24` VRAM `4.034–4.257 GiB`.
  - **Stage-2a diagnostic (`mlq 33417+33418`, `1,500` steps, `fwd_perm_weight=0.45`, `s2_fwd_lr_scale=0.03`, `L2-SP=1500`, `bilat_gen=0.30`):** Unfreezing `Forward-v6b` with `detach_fwd_from_list=False` jumped `NP500 ll_fwd 0.60844 -> 0.62631 (+0.01787)` and `H1 s_duel 0.32798 -> 0.36041 (+0.03243)`, but discriminative `L_list` overpowered `fwd_perm_weight=0.45`, drifting `head1_fwd_perm 0.10719 -> 0.11546` and tripping both `k64` (`0.10161`, `z +0.03515`) and `k128` (`0.10312`) SwapGuard while overall `NP500` (`0.63707`) and `H1` (`0.30493`) dipped slightly.

### Question & Treatment vs Control
Starting from `runs/specuni/v32_deepscale_stage1/ema_stage2a.pt` (read-only) into a new output directory `runs/specuni/v32_s2b_sglock/`, can a tight `1,500`-step SwapGuard-locked Stage-2b schedule capture Stage-2a's `ll_fwd` and `s_duel` representation sharpening WITHOUT tripping `k64`/`k128` SwapGuard?
- **Treatment (`v32_s2b_sglock`, `1,500` steps, cosine decay to 0):**
  - `s2_fwd_perm_weight = 1.50` (`3.33x` stronger shift-invariant `ll_fwd_perm` anchor vs `0.45`)
  - `s2_fwd_lr_scale = 0.015` (`0.5x` Stage-2a's `0.03x` base LR on `Forward-v6b`)
  - `s2_l2sp_weight = 3000.0` (`2x` Stage-2a's `1500.0`)
  - `s2_bilat_gen_weight = 0.45` (`1.5x` Stage-2a's `0.30`)
  - All other hyperparameters matched to Stage-2a (`B=4`, `6L` cross / `4L` duel, `65/35` LibOpen2+HardTan / `s3_fit`, `2x` Orbitrap, `bag_ce_drop_prob=0.25`, `s2_lr=1.5e-4`, `s2_perm_weight=0.45`, `--freeze-latent-ce`, `--no-detach-fwd-from-list`, `--compile`).

### Falsifiable Pre-Run Predictions & Kill/Promote Bar
1. **SwapGuard Lock:** `3.33x` stronger `fwd_perm_weight=1.50` + `0.015x` Fwd6b LR + `L2-SP=3000` + `bilat_gen=0.45` will hold `head1_fwd_perm <= 0.109` (vs Stage-2a's `0.11546`) and keep BOTH `k64 <= 0.100` and `k128 <= 0.100` (`z <= 0.020`, `0` NaNs/overflows).
2. **Physics Gain vs Stage-1 Control:** Expect `NP500 ll_fwd` to lift `+0.006` to `+0.012` over `0.60844` and `H1 s_duel` to lift `+0.010` to `+0.025` over `0.32798`. Uncertainty: because Stage-2a dipped overall `NP500` (`0.64363 -> 0.63707`) and `H1` (`0.30823 -> 0.30493`) due to `r_cross` regression (`0.62416 -> 0.61543`, `0.22504 -> 0.20300`), `s2_lr=1.5e-4` with `B=4` may either preserve `r_cross` under the gentler Fwd6b shift or still trade `r_cross` against `ll_fwd`/`s_duel`.
3. **Hard Promotion Bar (vs `v32 Stage 1`):**
   - Strictly PASS `k64 <= 0.100` AND `k128 <= 0.100` (`z <= 0.05`, `0` NaNs/overflows) AND `<= 4.5 GiB` T4 FP16 VRAM (`cap120k, ck=24`).
   - Strictly beat `v32 Stage 1` on `NP500 > 0.64363` AND `H1 > 0.30823` AND `W1 Strict >= 0.41207`.
   - If PASS: run `Clean Slim-Stack Issuer v2.1` plug-in check.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Stage-2b train (`1,500` steps, `B=4`, `compile`) | `5.0 min` (300s steady) | `6–10 min` (warm cache) | `25m` | `4.5 / 5.7 GiB` | `12G` | `26–30 / 28G` |
| Full Gate Eval + Issuer Export + T4 `cap120k, ck=24` VRAM | `10 min` | `15–18 min` | `30m` | `3.5 / 4.6 GiB` | `10G` | `18–20 / 20G` |
| Unit tests (`cpujob --mem 8G --threads 4`) | `5 s` | `10–20 s` | — | `0.6 / 1.5 GiB` | `8G` | `0G` |
| (Conditional on PASS) Clean Slim-Stack Issuer v2.1 (`cpujob`) | `1.5 min` | `2.5–3.5 min` | — | `2.5 / 3.0 GiB` | `6G` | `0G` |

### 2026-12-06 Measured Results & Post-Run Verdict (`NO-GO`)

#### 1. Artifacts & Compliance
- **Checkpoint:** `runs/specuni/v32_s2b_sglock/ema_stage2a.pt` (`155 MB`, SHA-256 `b7e7c3f5bfe2e6a7762f6940f9a93408f4e4f655f3cbe8582bb7a5302c36f25f`). `runs/specuni/v32_deepscale_stage1/` was read-only and untouched.
- **Reports:**
  - Gate report: `data/tmp/specuni_v32_s2b_sglock_20261206/gate_v32_s2b_sglock_1500/v32_s2b_sglock_1500_gate_report.json`
  - T4 FP16 VRAM check (`cap120k, ck=24`): `data/tmp/specuni_v32_s2b_sglock_20261206/t4_vram_cap120k_ck24.json`
- **Compliance & Numerics:** `v4_leak_check = 0`, `h2_mask_leak_check = 0`, `0` NaNs, `0` remaining edge/hit overflows (`2` retried and resolved on `W1`). Unit tests (`tests/test_specuni_v32_deepscale.py`, `mlq 33466`): `4/4 passed` in `4.34 s`.

#### 2. Standalone Pure-Physics Results (NoRAG, Intact Slates, `chunk_k=24`)
| Metric | `v32 Stage-1` (Control) | `v32 Stage-2a` (`mlq 33417+33418`) | **`v32 Stage-2b sglock`** (`mlq 33463+33464`) | Delta vs `v32 Stage-1` | Kill/Promote Bar |
|---|---:|---:|---:|---:|---|
| **NP500-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | `0.64363` (`0.60844 / 0.62416 / 0.62744`) | `0.63707` (`0.62631 / 0.61543 / 0.62447`) | **`0.65109`** (`0.62760 / 0.63195 / 0.61217`) | **`+0.00746`** | PASS (`> 0.64363`) |
| **H1-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | `0.30823` (`0.21813 / 0.22504 / 0.32798`) | `0.30493` (`0.21380 / 0.20300 / 0.36041`) | **`0.31024`** (`0.20315 / 0.22845 / 0.33557`) | **`+0.00201`** | PASS (`> 0.30823`) |
| **H1 Zero-CE drop** | `0.00000` | `0.00000` | **`0.00000`** | `0.00000` | PASS |
| **W1 Strict (`2,736`) NoRAG** | **`0.41207`** | — | `0.40958` | **`-0.00249`** | **FAIL** (`< 0.41207`) |
| **W1 `C2 / C3 / e180 / disj / envnp`** | `0.53539 / 0.25884 / 0.48803 / 0.39878 / 0.44024` | — | `0.53092 / 0.26045 / 0.48883 / 0.39607 / 0.41493` | `envnp -0.02531` | — |
| **SwapGuard `k64`** (`right / perm / rho / z`) | **`0.64725 / 0.09849 PASS / 0.08356 / +0.00221`** | `0.64223 / 0.10161 FAIL / 0.09100 / +0.03515` | `0.65308 / 0.10005 FAIL / 0.09619 / +0.04794` | `perm +0.00156`, `z +0.04573` | **FAIL** (`> 0.100`) |
| **SG `k64` `head1_fwd`** (`right / perm / z`) | `0.61615 / 0.10719 / -0.0315` | `0.63314 / 0.11546 / +0.0219` | `0.63710 / 0.11767 / +0.02670` | `perm +0.01048` | Prior drift worsened |
| **SwapGuard `k128`** (`right / perm / rho / z`) | **`0.64292 / 0.09847 PASS / 0.04889 / -0.10443`** | `0.63634 / 0.10312 FAIL / 0.04516 / -0.05859` | `0.65039 / 0.10046 FAIL / 0.04597 / -0.07209` | `perm +0.00199` | **FAIL** (`> 0.100`) |
| **T4 FP16 VRAM (`cap120k, ck=24`)** | `4.034–4.257 GiB` | — | **`4.034–4.257 GiB`** (`H1 4.199`, `NP500 4.257`, `W1 4.034`) | `0.000` | PASS (`<= 4.5 GiB`) |

#### 3. Causal Diagnosis & Compute Telemetry
- **Why it failed (prediction falsified on SwapGuard lock):** Despite `3.33x` stronger `fwd_perm_weight=1.50`, `0.5x` lower Fwd6b LR (`0.015x`), `2x` stronger `L2-SP=3000`, and `1.5x` stronger `bilat_gen=0.45`, `head1_fwd_perm` still drifted from `0.10719 -> 0.11767` (even higher than Stage-2a's `0.11546`) and `k64 z_perm_true` drifted `+0.00221 -> +0.04794`. Simultaneously, `NP500 ll_fwd` jumped `+0.01916` (`0.60844 -> 0.62760`) while out-of-distribution `H1 ll_fwd` dropped `-0.01498` (`0.21813 -> 0.20315`) and `W1 envnp` dropped `-0.02531` (`0.44024 -> 0.41493`). This split is the signature of discriminative `L_list` (`detach_fwd_from_list=False`) injecting NP-corpus candidate priors into `Forward-v6b` faster than noisy `perm_b=2` wrong-spectrum penalties at `B=4` can remove them.
- **Verdict:** **NO-GO.** Keep `v32 Stage-1` (`runs/specuni/v32_deepscale_stage1/ema_stage2a.pt`) as the promoted pure-physics checkpoint; skip Issuer plug-in. Any future Head-1 upgrade should train `Forward-v7` under pure generative `bilat_gen` (without `L_list` backprop into `ll_fwd`).

| Job (`mlq`) | Stage | Wall | Peak VRAM / Decl | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|
| `33466` | Unit tests (`test_specuni_v32_deepscale.py`, `cpujob`, 4/4 pass) | `6 s` | `0.0G / 0G` | `0.57G / 4G` |
| `33463` | Stage-2b train (`1,500` steps, `B=4`, `compile`) | `7m 09s` (`428.8 s`) | `31.2G / 28G` | `4.9G / 12G` |
| `33464` | Full Gate Eval (`H1/NP500/W1/k64+k128 SG`, `ck=24`) | `14m 25s` (`865.1 s`) | `<=20G / 20G` | `4.1G / 10G` |
| `33465` | T4 FP16 VRAM check (`cap120k, ck=24`) | `<1 m` | `4.257G alloc / 12G` | `3.0G / 6G` |
