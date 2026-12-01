---
date: 2026-12-01
line: forward-v5
arm: contrastive-v1
status: completed
result: "Forward-v5-Contrastive v1 (7.73M Head-1-only ForwardPhysicsV5 + LatentCEEstimator, 8k steps B=4 perm_b=2 K=24 S<=6 on 20,658 V4-clean S3 fit bags, chem_lr=1.5e-4, L_list=1.0 + L_peak=0.35 margin=1.5 + L_bilat_gen=0.35 + L_fwd_perm=0.50 + L2-SP=0.02; mlq 31281 train 1347s + mlq 31282 dual 5-panel eval 494s) REGRESSED significantly vs in-process v5-physics-v3 (ema_fixed.pt) on ALL 5 panels: SwapGuard NP500-k64 .58294/.11206/rho=.19570 FAIL vs .63075/.10591/rho=.11675 (-0.04780*, 95% CI [-.0786,-.0185]), NP500-k128 .57463 vs .62102 (-0.04640*, [-.0780,-.0168]), H1-k128 .12811 vs .20372 (-0.07561*, [-.1216,-.0313]), W1 strict .27048 vs .31504 (-0.04456*, [-.0574,-.0325]), W1 disj .27895 vs .32177 (-0.04282*, [-.0578,-.0283]), and trailed v7-arch Head-1 ll_fwd on all panels. Diagnosis: unscaled cross_entropy(ll_fwd) + margin=1.5 peak hinge at high chem_lr=1.5e-4 with negligible L2-SP (8.8e-7 weighted) over-sharpened within-bag ll_fwd std by +34%..+92% (NP500 0.735->0.984, H1 0.391->0.752) and collapsed generative mean LL by ~2.0 nats (-4.38->-6.40, H1 -2.42->-4.05), memorizing S3 fit bags (L_list 1.26->0.68 while L_perm stayed flat 1.15->1.15)."
topics: forward-model, training-recipe, neural-ranker
---

## 2026-12-01: contrastive-v1 (forward-v5) — Peak-Level Contrastive Forward-v5 + Shift-Invariant SwapGuard + LatentCEEstimator

### Question
Does training standalone Head-1 `ForwardPhysicsV5` (`7.73M` params, warm-started from `runs/forward/v5-physics-v3/ema_fixed.pt`, with zero-init `LatentCEEstimator`) directly on V4-clean `lists-s3-strict` same-formula `K=24` bags with:
1. Same-formula listwise contrastive `bilateral_ll` loss (`L_list_fwd = 1.0`) with full gradient reaching `forward_v5.mol` (GNN) + `forward_v5.frag_set` (cascade) + kinetics (`0.5x` LR = `1.5e-4`, `obs` at `0.1x` = `3e-5`),
2. Differentiable peak-level contrastive margin loss (`L_peak_contrast = 0.35`, `margin = 1.5` nats, `diff_thresh = 0.05`) on `peak_gain = softplus(peak_signal + log_range - noise.detach())` contrasting truth against its hardest same-formula rival over diagnostic peaks,
3. Shift-invariant SwapGuard regularization (`L_fwd_perm = 0.50`, no zero-mean offset penalty) directly on `bilateral_ll` across real circularly-shifted wrong-spectrum bags,
4. Live generative truth-scan bilateral NLL (`L_bilat_gen = 0.35`) + gentle L2-SP anchor (`0.02`) to `v5-physics-v3`, and
5. Auxiliary `LatentCEEstimator` Huber supervision (`ce_drop_prob = 0.25, ce_aux_weight = 0.15`) + domain-rebalanced sampling (`timstof=0.85, qtof=1.40, orbitrap=1.15, itft=1.25`),

push standalone Head-1 `Forward-v5-Contrastive` significantly above `v5-physics-v3` and `v7-arch` Head-1 `ll_fwd` across `NP500-k128`, `H1-k128`, and `W1 disj` while strictly passing SwapGuard (`perm <= 0.095, median_rho <= 0.14`)?

### Prior Evidence Checked (`casmi.records find`)
- `docs/ideas/peak-level-contrastive-forward.md`: `DiffFrag-v1` (mlq 27856) lifted `NP500-k128` to `.652` (+0.044 over Forward-v4.0) and `W1` to `.320` (+0.032), proving same-formula peak-level contrast has real signal, but was held due to `perm = .102 > .100` (no SwapGuard regularization) and `H1-k128 = .158` (no unknown-CE modeling / domain rebalancing).
- `2026-12-01_specuni_v17-warm-phys.md`: `LatentCEEstimator` (`ce_drop=0.20, ce_aux=0.15`) + domain rebalancing lifted H1 Head-1 `ll_fwd` by `+0.01225` (`.18253 -> .19478`), while `SpecUni` kept Head 1 behind a `.detach()` firewall from `L_list`.
- `2026-11-30_specuni_v7-arch.md`: `v7-arch` Head-1 `ll_fwd` baseline: `W1 disj = .31533`, `H1-k128 = .18253`.

### Pre-Run Predictions
- **SwapGuard `NP500-k64`**: `right .625 -> .650..0.660`, `perm <= 0.095`, `median_rho <= 0.14` (PASS).
- **`NP500-k128` standalone**: `.620 -> .648..0.658` (`+0.028..+0.038` over `v5-physics-v3`, significant paired CI).
- **`H1-k128` standalone (`0%-CE` Orbitrap)**: `.183 -> .225..0.245` (`+0.042..+0.062`, driven jointly by `LatentCEEstimator` + same-formula contrastive GNN + domain rebalancing).
- **`W1 disj` standalone**: `.315 -> .340..0.355` (`+0.025..+0.040`).
- **Compute & Memory Budget (single combined GPU job on RTX 5090)**:
  - Model: `7.73M` params (Head-1-only, zero Head 2/3/4).
  - Training: `8,000` steps (`B=6, perm_b=3, K=24, S<=8`), analytic minimum `~45-70 ms/step` -> `~360-560 s` (`6.0-9.3 min`).
  - Dual 5-panel eval (`contrastive_v1` + `v5_physics_v3` baseline in-process): `~4-5 min`.
  - Total predicted GPU time: `~11-15 min` (`~0.22 GPU-h`), time limit `35m`.
  - Predicted peak host anon RSS: `~4.5-5.5 GiB` (declared `--memory-max 8G`, ~1.5x margin); predicted peak VRAM: `~8-12 GiB` (declared `--vram 16`).

### Treatment, Control & Code
- **Treatment**: `ForwardContrastiveV5` (`src/casmi/forward/contrastive_v5.py`, branch `fwd5-contrastive`), warm-started from `runs/forward/v5-physics-v3/ema_fixed.pt`, trained for 8,000 steps on V4-clean `data/tmp/iso_unified_20261124/lists-s3-strict/` + `data/e2s/kmine2/{packed,spectra}`.
- **Control**: Stock `runs/forward/v5-physics-v3/ema_fixed.pt` evaluated in-process with the exact same Head-1-only scorer for paired 5,000-draw family-bootstrap 95% CIs, plus `v7-arch` Head-1 `ll_fwd` reference numbers.
- **Unit tests**: `tests/test_fwd5_contrastive.py` (4/4 PASS: GNN+cascade gradient flow from `L_peak_contrast`, full-loss + `LatentCEEstimator` grad flow, exact candidate-permutation invariance & shift-invariant SwapGuard, BF16 finiteness & `SpecUni.load_forward_v5_warm_start` drop-in compatibility).
- **Compliance**: Zero NIST, zero third-party weights, zero `pc_sids`, zero `domain_id` in chemistry, strict V4 zero-exposure, never touches sealed H2.

## 2026-12-01: Measured Results

### 1. Gate 0 — Unit Tests & Lint — PASS
- `pytest tests/test_fwd5_contrastive.py`: **4/4 PASS** (`4.16s`, all under 2 s CPU / 300 MB memory budget).
- `ruff check src/casmi/forward/contrastive_v5.py tests/test_fwd5_contrastive.py`: clean (removed unused `pytest` import in test file).

### 2. Run & Compute Accounting (`mlq 31281`, `mlq 31282`)
- **Training (`mlq 31281`, `fwd5-contrastive-v1c`, `B=4, perm_b=2, K=24, S<=6`, `8,000` steps on `20,658` V4-clean S3 fit bags):** `1,337.9s` (`22.3 min`, `167.2 ms/step` mean, `96-127 ms/step` late; `~0.37 GPU-h`), peak host anon RSS `6.59 GiB` (declared `8G`), peak VRAM `31.17 GiB` (above `18G` declared — `B=4, K=24, S<=6` heavy-fragment spikes; note `mlq 31279/31280` were killed early while tuning `B`/`S`). Saved `runs/forward/v5-contrastive-v1/{ema_contrastive.pt,ema_forward_v5.pt}` at step 8,000, then exited 1 at the start of inline eval due to a `KeyError: 'qid'` bug in `score_head1_panel` (fixed before `mlq 31282`).
- **Dual 5-Panel Eval (`mlq 31282`, `--eval-only runs/forward/v5-contrastive-v1/ema_contrastive.pt --eval-batch-queries 8`, exit 0):** `493.7s` (`8.2 min` total: `247.2s` `contrastive_v1` + `240.2s` `v5_physics_v3`), peak host anon RSS `3.73 GiB` (declared `6G`), GPU busy `94.2%`, peak VRAM `29.49 GiB` (above `8G` declared due to `batch_queries=8` on `W1`; `H1-k128` at `batch_queries=1` used `6.95 GiB`).

### 3. Standalone 5-Panel Results + 5,000-Draw Paired Family-Bootstrap 95% CIs (`mlq 31282`)
Source: `runs/forward/v5-contrastive-v1/eval_summary.json` (and `data/tmp/specuni_v7_arch_20261130/eval_full/eval_report.json` for `v7-arch` Head-1 `ll_fwd`).

| Panel | `v5-physics-v3` (in-process control, `ema_fixed.pt`) | `SpecUni v7-arch` Head-1 `ll_fwd` | **`Forward-v5-Contrastive v1`** (`ema_contrastive.pt`, 8k) | Delta `contrastive_v1 - v5_physics_v3` (95% CI) |
|---|---:|---:|---:|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.63075 / .10591 / .11675` (FAIL `perm`) | `.62356 / .10258 / —` | **`.58294 / .11206 / .19570`** (FAIL) | **`-0.04780*`** `[-.07861, -.01850]` (`perm +.00615`, `rho +.07895`) |
| **NP500-k128** | `.62102` (`63.9 ms/q`) | `.61672` | **`.57463`** (`68.0 ms/q`) | **`-0.04640*`** `[-.07798, -.01684]` |
| **H1-k128** (`154 primary`) | **`.20372`** (`6.98 GiB`) | `.18253` | **`.12811`** (`6.95 GiB`) | **`-0.07561*`** `[-.12163, -.03128]` |
| **W1 `strict_2736`** | **`.31504`** | `.30491` | **`.27048`** | **`-0.04456*`** `[-.05738, -.03252]` |
| **W1 `disjoint_1713`** | **`.32177`** | `.31533` | **`.27895`** | **`-0.04282*`** `[-.05784, -.02825]` |
| **W1 `w1_pool_np`** | **`.18096`** | `.17029` | **`.16610`** | `-0.01486` |

### 4. Failure Diagnosis (Implementation Locus — Does Not Falsify Peak-Level Contrast)
Every pre-run prediction was decisively falsified (`contrastive_v1` lost by `-0.043` to `-0.076` MRR@25 across all 5 panels and degraded SwapGuard `perm` and `median_rho`). Inspecting `runs/forward/v5-contrastive-v1/steps.jsonl` and the saved eval parquets isolates the mechanism cleanly:

1. **Unbounded score over-sharpening + generative calibration collapse (same failure mode as `Forward-v4.1-disc`):**
   - `np500_table_k64`: `ll_fwd` mean `-4.201 -> -6.211` (`-2.01` nats), within-bag `sd` `0.710 -> 1.000` (`+41%`).
   - `np500_k128`: `ll_fwd` mean `-4.375 -> -6.402` (`-2.03` nats), within-bag `sd` `0.735 -> 0.984` (`+34%`).
   - `h1_k128`: `ll_fwd` mean `-2.419 -> -4.046` (`-1.63` nats), within-bag `sd` `0.391 -> 0.752` (`+92%`).
   - Applying unscaled `F.cross_entropy(ll_fwd, tgt)` (no learnable temperature `tau`) + `L_peak_contrast` (`margin = 1.5` nats per diagnostic peak) directly to raw `bilateral_ll` (natural within-bag `sd ~ 0.39-0.73`) forced the model to inflate emission contrasts at the cost of `-2.0` nats of generative calibration.
2. **High backbone LR + negligible L2-SP anchor + S3-only memorization:**
   - `chem_lr = 1.5e-4` (5-10x higher than SpecUni's `1.5e-5`–`3e-5` backbone LR) with `l2sp_weight = 0.02` (`l2sp` reached `4.4e-5`, weighted contribution `8.8e-7` — effectively zero) drifted all `7.73M` pretrained `ForwardPhysicsV5` weights to fit the `20,658` S3 fit bags (`L_list` fell `1.260 -> 0.681`, `L_peak` `1.549 -> 1.279`).
   - `L_fwd_perm` stayed flat (`1.151 -> 1.154`) with noisy `perm_b = 2`; while wrong-spectrum within-bag `sd` shrank (`0.400 -> 0.315`), rank-order leakage (`median_rho .11675 -> .19570`) and `perm` (`.10591 -> .11206`) both worsened.
3. **Control takeaway:** Stock `runs/forward/v5-physics-v3/ema_fixed.pt` remains the strongest standalone Head-1 forward model (`.20372` H1, `.32177` W1 disj, `.62102` NP500-k128, `.63075` SG right). Any future standalone contrastive forward attempt must (a) decouple contrastive logit temperature `tau` from generative `bilateral_ll` (or apply bounded residual corrections), (b) use a 10x lower backbone LR + meaningful L2-SP / generative library replay, and (c) validate at an early step-2k SwapGuard kill gate before running 8k steps.

### 5. Artifacts & Compliance
- **Checkpoints & Eval:** `runs/forward/v5-contrastive-v1/{ema_contrastive.pt,ema_forward_v5.pt,eval_summary.json,steps.jsonl}` (not promoted; superseded by stock `v5-physics-v3`).
- **Idea log updated:** `docs/ideas/peak-level-contrastive-forward.md`.
- **Compliance:** Zero NIST, zero third-party weights, zero `pc_sids`, strict V4 zero-exposure, never touched sealed `H2`.
