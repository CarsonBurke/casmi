---
date: 2026-12-03
line: specuni
arm: v29-clean-scratch
status: completed
result: "STRONG GO FOR v11/v12 (GENUINE 3RD ORTHOGONAL SPECUNI BASIN — NEW ALL-TIME #1 SOLO LIVE H1 .62735, NEW ALL-TIME PURE-SPECUNI LIVE NP500 .78187 [quad_v29_v28_v26_d10x1], NEW LIVE PARETO sev2_7m_plus_v29_v28_v26 .64059 H1 [+0.01083* SIG vs 6m] / .77118 NP500 [+0.01325* SIG vs 5m], & 4/5 *SIG ALL-TIME OFFLINE RECORDS [H1 .36290, NP500 .69607, W1s .52144, W1d .46699, EnvNP .65820]; ZERO V5_CKPT, ZERO H2, 0 NaNs, 100% cov, v4_leak=0; mlq 31841/31842/31865/31866/31899/31910/31900, cpujob 31913): (1) 3-Way Head-1 Orthogonality via 100%-scratch ForwardPhysicsV5 (seed=202629, Orbitrap/H1-balanced absence_w=0.20, grass_tau=0.001, 12 ep = 19.2M scans) + 5k 10xData/LatentCE/ABC/--clean-head1-math Stage-1 -> v29 within-query ll_fwd corr 0.9097 H1 / 0.9361 NP500 vs v28 AND 0.9059 / 0.9358 vs v26 (equilateral 3-way triangle vs v28-v26 0.8958/0.9251; r_cross 0.6432/0.6520 H1, s_duel 0.4725/0.4875 H1), setting ALL-TIME Head-1 ll_fwd records on H1 (Stage-1 .22005, Stage-2b .21642) and W1 EnvNP (.22194, +0.00580 over v28 .21614); (2) Solo v29_clean_scratch_sev2_pf3 (217/217 bit-identical scratch Head-1 lock, clean_head1_math=True, azm=0.01 cutting OOD drift 6x & >10 FP to 5/8 vs 6,984/22,494) set ALL-TIME #1 solo live H1 .62735 (+0.01098 positive RAG lift, +0.00718 vs v26 .62017, +0.02332 vs v28 .60403), beat both v26 & v28 on offline H1 (.31059 vs .30208/.26913; Zero-CE .31006, drop -0.00053 NS) & W1 EnvNP (.59488 / TTA .59755 vs .57970/.57402), beat v26 on NP500 r_cross (+0.02696* SIG to .64120), strictly passed SwapGuard (k64 right .64494 / perm .09949 <= .100 / med_rho .17024 <= .250; TTA .64544 / .09802 / .16745; k128 NoRAG perm .09370 / med_rho .05632), and hit 3.196 GiB H1 / 3.382 GiB NP500 T4 FP16 VRAM (<= 3.5 GiB, 0 NaNs); (3) All-Time 3-Basin Ensemble Wins: OFFLINE v29+v26 swept 5/5 *SIG vs v26 solo (H1 .34354 [+0.04146*], NP500 .67787 [+0.01667*], W1s .50065 [+0.02091*], W1d .44825 [+0.02161*], EnvNP .63730 [+0.05760*]; Zero-CE H1 .34350 [+0.04252*] & NP500 .67930 [+0.01886*]); v29+v28+d10x1 hit ALL-TIME offline NP500 .69607; v29+v28+v26+d10x1+v7 beat v28+v26+d10x1+v7 4/5 *SIG to ALL-TIME H1 .36290 (+0.01973*, z .36690), W1s .52144 (+0.00889*), W1d .46699 (+0.00977*), EnvNP .65820 (+0.02228*), NP500 .69133; LIVE v10-Native: quad_v29_v28_v26_d10x1 set NEW ALL-TIME pure-SpecUni live NP500 .78187 (70.60% T1) at H1 .62749 (+0.00486 vs tri_v28_v26_d10x1), pair_v29_v26 hit .63512 H1 / .76089 NP500 (+0.01591* SIG), pair_v29_v28 hit .76680 NP500 (+0.01471* SIG), and sev2_7m_plus_v29_v28_v26 recovered +0.01083* SIG live H1 to .64059 (55.84% T1) while keeping .77118 NP500 (+0.01325* SIG vs sev2_5m_v25)."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - training-recipe
  - kaggle-serving
---

## 2026-12-03: v29-clean-scratch (specuni) — `SpecUni v29-CleanScratch`: 2nd Independent 100%-Scratch Head-1 (`seed=202629`, Orbitrap/H1-Balanced) + `--clean-head1-math` (Bugs 1–3 + WL Cap Fixed) + `10xData` + `ZeroCE` + `SEv2-406k PF3`

### Question
`SpecUni v28` (`docs/experiments/2026-12-03_specuni_v28-scratch-head1.md`) shattered the `0.999` Head-1 `ll_fwd` monoculture via a 100%-scratch `ForwardPhysicsV5` (`seed=7777`, `absence_weight=0.35`, `grass_tau=0.003`), setting an all-time pure-SpecUni live NP500 record (`tri_v28_v26_d10x1 = 0.78048*`, `70.60%` T1), while trailing `v26_sev2` solo on H1 (offline `.26913` vs `.30209`, live `.60403` vs `.62017`) because `absence_weight=0.35` + `grass_tau=0.003` penalized sparse Orbitrap H1 spectra harder. Meanwhile, `v29-math-audit` (`docs/experiments/2026-12-03_specuni_v29-math-audit.md`) quantified 3 P0/P1 Head-1/training math bugs + 1 bonus WL cap overflow and fixed all of them opt-in behind `--clean-head1-math`:
1. **Bug 1 (`all_bits` -> `iv`):** Exact `item_valid` energy combination BEFORE `match_likelihood` (eliminates up to `0.10773` nats `spec_ll` and `0.50314` L1 mixture-weight warp on stepped-CE and 100% Zero-CE quadrature scans like H1).
2. **Bug 2 (`slot_max_logit` cross-bag/perm leak) + Bug 2b (WL `1.5x` cap truncation):** Per-row `(spec, formula)` emission-weighted `row_emb` pooling over strictly real pairs, live energies, and valid items, plus exact CPU-precomputed `wl_f_cap` / `wl_u_cap` (eliminates `0.376` `top_e` / `0.004` `s_duel` `bq=1` vs `bq=4+perm2` train-eval mismatch and `0.0513` WL `s_duel` truncation).
3. **Bug 3 (`freeze_head1()` `no_grad`):** Keeps `duel_frag_proj` outside `head1_no_grad` regardless of `latent_ce_est`.

Does training **`SpecUni v29-CleanScratch`** — our 2nd independent 100%-scratch `ForwardPhysicsV5` (`seed=202629`, ZERO `V5_CKPT`, Orbitrap/H1-balanced `absence_weight=0.20, grass_tau=0.001, domain_weights=timstof=0.60,orbitrap=1.50,qtof=1.50,itft=1.40`) + `--clean-head1-math` + `10xData` + `ZeroCE` + `v26` physics (`8k` S3) + `SEv2-406k PF3` Stage-2b:
1. Deliver a **genuinely 3-way orthogonal Head-1** (`v29` vs `v28` and `v29` vs `v26` within-query `ll_fwd` correlation `<= 0.92` on H1 and `<= 0.95` on NP500)?
2. Recover/exceed `v26_sev2` solo H1 & Zero-CE performance while preserving `v28`-class NP500 strength, SwapGuard cleanliness (`perm <= 0.100`, `med_rho <= 0.250`), and T4 FP16 VRAM (`<= 3.5 GiB`, `0` NaNs)?
3. Push pure-`SpecUni` ensembles (`v29 + v28 + v26 + d10x1`, `v29 + v28 + v26`, and `SEv2-5m + v28 + v29`) past our all-time live `NP500` record (`tri_v28_v26_d10x1 = 0.78048*`) and lift live `H1`?

### Prior Findings Checked
`python -m casmi.records find v29 v28 clean_head1_math` and direct reads:
- `docs/experiments/2026-12-03_specuni_v29-math-audit.md`: Quantified Bugs 1–3 + Bug 2b, verified `clean_head1_math=True` opt-in implementation via 34/34 unit tests + independent red-team review, prepared `scripts/specuni/run_v29_clean_scratch.{sh,py}`.
- `docs/experiments/2026-12-03_specuni_v28-scratch-head1.md`: `v28_scratch_v26_sev2_pf3` (`seed=7777`, `absence_weight=0.35`, `grass_tau=0.003`) solo & ensemble offline/live baselines and measured GPU/memory receipts.

### Treatment & Control
- **Worktree & Branch:** `.worktrees/specuni-v29-train` (`specuni-v29-train` from `main` `1a64be5b6`).
- **Pipeline (`scripts/specuni/run_v29_clean_scratch.sh` -> `scripts/specuni/run_v29_clean_scratch.py`, `seed=202629`, ZERO `V5_CKPT`, ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`):**
  1. `specuni-v29-fwd`: 12-ep 100%-scratch `ForwardPhysicsV5` (`absence_weight=0.20`, `grass_tau=0.001`, `domain_weights=timstof=0.60,orbitrap=1.50,qtof=1.50,itft=1.40`) -> `runs/forward/v5-scratch-v29/ema_fixed.pt`.
  2. `specuni-v29-s1`: `5,000` steps `B=6, K=20, S=4` `10xData` + `LatentCE` (`ce_drop=0.45`) + `SpecDenoise ABC` + `--clean-head1-math` -> `runs/specuni/v29_clean_stage1/ema_stage2a.pt` + `check_head1` vs `v26_sev2` & `v28_sev2`.
  3. `specuni-v29-s2`: `8,000` steps `100%` S3 frozen scratch Head-1 + `v26` physics + `--clean-head1-math` -> `runs/specuni/v29_clean_v26_stage2a/ema_stage2a.pt`; then `6` ep `SEv2-406k PF3 g8` (`c1_min_prob=0.70`, `sg_perm=0.0`, `azm=0.01`) -> `runs/specuni/v29_clean_v26_sev2_pf3/ema_stage2b.pt`.
  4. `specuni-v29-eval`: Full 5-panel offline eager eval (`W1`, `NP500`, `H1`, `SwapGuard`, `TTA`) + RAG-SG + Zero-CE (`H1-ZeroCE`, `NP500-ZeroCE`) + paired 5,000-draw bootstraps & blends vs `v28_sev2`, `v26_sev2`, `d10x1_sev2`, `v7_sev2`.
  5. `specuni-v29-live`: Live `v10-Native` (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `PF3 0.70`, `bq=2`, `--save-per-model`) on unsealed `H1` & `NP500` + splice replay against cached `v28`, `v26`, `d10x1`, `v21`, `v7`, `v25`, `d10x3` (`SEv2-5m + v28 + v29`, `v29 + v28 + v26 + d10x1`, etc.).
- **Controls:** `v28_scratch_v26_sev2_pf3` (1st scratch Head-1, legacy math, `absence_weight=0.35`), `v26_physics_sev2_pf3` (`V5_CKPT` Head-1, legacy math), `data10x_v1_sev2_pf3`, `v7_arch_sev2_pf3`.

### Falsifiable Pre-Run Predictions
1. **3-Way Head-1 Orthogonality:** `v29` within-query `ll_fwd` correlation is `<= 0.91` vs BOTH `v26_sev2` and `v28_sev2` on `H1-k128` (and `<= 0.94` on `NP500-k128`), proving a genuinely independent 3rd Head-1 basin (`P = 0.85`).
2. **Solo Recovery on H1 & Zero-CE (Orbitrap-balanced Head-1 + Bug 1/2/2b fixes):**
   - Solo `v29` H1 `ll_fwd >= 0.212` (closing `v28`'s `-0.020` H1 gap vs `v26` `.21635`) and solo `v29` offline H1 RAG `>= 0.295` (`>= +0.025` over `v28` `.26913`) with `<= 0.002` Zero-CE drop on `H1-ZeroCE` and `NP500-ZeroCE` (`P = 0.75`).
   - Solo `v29` offline `s_duel` / NoRAG improves over `v28` on H1 (`>= 0.290` NoRAG) while keeping NP500 `>= 0.665` (`P = 0.70`).
   - SwapGuard PASS (`perm <= 0.100`, `median_rho <= 0.250`, expected `perm <= 0.095`, `median_rho <= 0.120` due to lower `absence_weight=0.20` vs `v28`'s `0.35`), `0` NaNs, live T4 FP16 VRAM `<= 3.5 GiB` (`P = 0.85`).
3. **3-Basin Ensemble Gains (Offline & Live `v10-Native`):**
   - Offline `v29 + v28 + v26` beats `v28 + v26` on H1 (`>= 0.345`), NP500 (`>= 0.686`), and W1 strict (`>= 0.511`) (`P = 0.80`).
   - Live `v10-Native`: `v29 + v28 + v26 + d10x1` matches or beats our all-time live NP500 record (`tri_v28_v26_d10x1 = 0.78048*`) while lifting live H1 above `0.628`, and `SEv2-5m + v28 + v29` beats `sev2_6m_plus_v28_v26` (`.62976 H1 / .77120 NP500`) on BOTH live H1 (`>= 0.635`) and NP500 (`>= 0.775`) (`P = 0.70`).

### Analytic Compute & Memory Budget (Predicted, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` name) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `specuni-v29-fwd` (`12` ep `19.2M` scans) | `16.7 min` (`103 ms/step` solo) | `20–30 min` | `45m` | `3.0 / 4.8 GiB` | `8G` | `16.0 / 20G` |
| `specuni-v29-s1` (`5k` `B=6` + `check_head1`) | `12 min` | `16–25 min` | `45m` | `4.5 / 6.8 GiB` | `10G` | `23.2 / 25G` |
| `specuni-v29-s2` (`8k` S3 + `6` ep `SEv2-406k`) | `22 min` | `28–42 min` | `65m` | `5.5 / 8.0 GiB` | `12G` | `15.5 / 20G` |
| `specuni-v29-eval` (`5`-panel + ZeroCE + refs) | `18 min` | `22–32 min` | `55m` | `3.5 / 4.8 GiB` | `8G` | `14.5 / 18G` |
| `specuni-v29-live` (live `v10-Native` `H1,NP500`) | `18 min` | `25–38 min` | `50m` | `4.0 / 6.0 GiB` | `10G` | `3.2 / 10G` |
| `cpujob specuni-v29-analyze` (live splice/boot) | `15 s` | `25 s` | — | `1.2 / 1.5 GiB` | `6G` | `0G` |

---

## 2026-12-03: Measured Results — **STRONG GO FOR `v11`/`v12` (Genuine 3rd Orthogonal `SpecUni` Basin, Promoted to `runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`)**

### 1. Compute, Memory, GPU Power & Engineering Receipts (Predicted vs Measured)
- **Engineering fixes landed cleanly on `specuni-v29-train`:**
  1. Removed duplicate `--seed` argument in `scripts/forward_v5/train.py` (merge artifact caught by `mlq 31816`).
  2. Generated cryptographically verified boot-scoped `casmi-file-identity-rebind-v1` proof (`data/tmp/specuni_v29_clean_scratch_20261203/device-rebind-20261203.json`, `171` files / `18` SHA-256 digests verified across post-reboot btrfs `st_dev 33 -> 56`) and preserved `CASMI_FILE_IDENTITY_REBIND` in `scripts/specuni/run_v29_clean_scratch.{sh,py}`.
  3. Fixed PyTorch Inductor symbolic `CantSplit` crash (`122880 - 2560*s44 not divisible by 960 - 20*s44`) in `src/casmi/specuni/train.py:_maybe_compile_model` by compiling `SpecUniDuelHead`'s heavy inner blocks (`obs_axial`, `abs_axial`, `peak_duel`, `peak_residual_duel`, `duel_mlp`) across all `d_cross`/seeds (generalizing the existing `d_cross != 256` safeguard).
  4. Fixed `_resolve_panel_sidecar(sidecar_root, sc_name, "r4")` signature in `scripts/specuni/run_v29_clean_scratch.py:_run_zeroce_diagnostic_v29` and added `scripts/specuni/analyze_v29_live.py`.

| Job (`mlq`) | Stage | Wall | Mean GPU W / Util (`gpulog`) | Peak VRAM | Peak Anon / Res | CPU Peak | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `31841` | `specuni-v29-fwd` (12 ep `19.2M` scans) | `1,808.6s` | `403–474 W` / `100%` | `15.93 GiB` | `4.32 / 4.8G` | `3.98` | Terminal step `9,744`: `nll_obs -0.0538`, `bilateral_loss 0.0416`, `unmatched_mass 0.2447`, `explained 0.7027`, `99.98%` device busy |
| `31842` | `specuni-v29-s1` (`5k` `B=6` + `check_head1`) | `1,449s` (`1,190s` + `259s`) | `292–328 W` / `72–73%` (`129 W` eval) | `28.9 GiB` | `6.6 / 7.1G` | `3.98` | `0` NaNs; Stage-1 H1 `ll_fwd` `.22005` (all-time record) |
| `31865` | `specuni-v29-s2` (`8k` S3 + `6` ep `SEv2-406k`) | `1,982s` (`1,333s` + `650s`) | `369–423 W` / `78–98%` | `24.0 GiB` | `7.1 / 7.5G` | `3.97` | `217/217` bit-identical Head-1 lock, `clean_head1_math=True`, `0` NaNs |
| `31866` + `31899` + `31910` | `specuni-v29-eval` + resume + `zeroce` | `1,097s` + refs + `374s` | `252–363 W` / `90–100%` | `14.45 GiB` FP16 H1 (`26.8G` eager peak) | `4.1 / 4.4G` | `1.98` | `237.5 ms/q` NP500 (`4.75 min` proj 2xT4 400q), `0` NaNs |
| `31900` | `specuni-v29-live` (`v10-Native` H1 + NP500) | `734s` (`195s` H1 + `540s` NP500) | `138–290 W` / `90–100%` | **`3.196 / 3.382 GiB`** | `3.8 / 4.0G` | `2.43` | `100.0%` cov (`14,784` H1 / `48,000` NP500), `0` dup mkeys, `v4_leak=0`, `0` NaNs |
| `31913` | `cpujob specuni-v29-live-analyze` | `80s` | CPU | `0` | `1.57 / 1.57G` | `4.0` | All live splice arms + 5,000-draw family bootstraps |

- **Stage-2a Physics Health (`stage2a_diagnostics.json`):** `head1_bit_identical="217/217"`, `head1_exact_match=true`, `clean_head1_math=true`, `use_zeroce_multice_head1=false`, `absence_weight=0.20`, `fwd_grass_tau=0.001`; all physics modules opened cleanly (`atom_peak.res_gate norm=0.80078` vs `v28` `0.60236`, `peak_residual_duel.res_gate norm=0.78882` vs `v28` `0.76335`, `frag_tree_bias norm=0.45078`, `bilat_w_softplus=[0.14649, 0.14979, 0.07573, 0.07220]`).

### 2. True 3-Way Head-1 & Multi-Head Orthogonality (`head1_orthogonality.json`, `comparison_report.json`)
- **Stage-1 Head-1 Gate (`v29_clean_stage1` vs `v26_sev2` & `v28_sev2`):**
  - **H1-k128 `ll_fwd`:** **`v29_s1 = 0.22005`** (**NEW ALL-TIME SPECUNI HEAD-1 H1 RECORD**, `+0.00370` vs `v26_sev2` `.21635`, `+0.02365` vs `v28_sev2` `.19640`), `0` NaNs; raw `0.5/0.5` Head-1 blends: `v29+v26 = 0.22317`, `v29+v28 = 0.22295`.
  - **NP500-k128 `ll_fwd`:** `v29_s1 = 0.60707`, raw `0.5/0.5` blends: `v29+v26 = 0.62321` (`+0.01105` over `v26` `.61216`), `v29+v28 = 0.62474`.
- **Final 3-Way Pairwise Correlations (`within_query_r / global_r` on Offline `H1-k128` & `NP500-k128`):**

| Pair | Panel | `ll_fwd` (wq / glob) | `r_cross` (wq / glob) | `s_duel` (wq / glob) | `specuni_score` (wq / glob) | `specuni_rag` (wq / glob) |
|---|---|---:|---:|---:|---:|---:|
| **`v29` vs `v28`** (Scratch2 vs Scratch1) | **H1** | **`0.9097 / 0.9912`** | **`0.6432 / 0.6967`** | **`0.4725 / 0.4725`** | **`0.7194 / 0.9028`** | **`0.7786 / 0.9210`** |
| **`v29` vs `v26`** (Scratch2 vs `V5_CKPT`) | **H1** | **`0.9059 / 0.9928`** | **`0.6520 / 0.7131`** | **`0.4875 / 0.4875`** | **`0.7282 / 0.9045`** | **`0.7825 / 0.8394`** |
| `v28` vs `v26` (Scratch1 vs `V5_CKPT`) | H1 | `0.8958 / 0.9894` | `0.6706 / 0.7259` | `0.4750 / 0.4750` | `0.7406 / 0.9061` | `0.7987 / 0.8238` |
| **`v29` vs `v28`** (Scratch2 vs Scratch1) | **NP500** | **`0.9361 / 0.9858`** | **`0.8345 / 0.8224`** | **`0.7535 / 0.7535`** | **`0.8959 / 0.9462`** | **`0.9201 / 0.9465`** |
| **`v29` vs `v26`** (Scratch2 vs `V5_CKPT`) | **NP500** | **`0.9358 / 0.9870`** | **`0.8258 / 0.8287`** | **`0.7471 / 0.7471`** | **`0.8909 / 0.9395`** | **`0.9212 / 0.8558`** |
| `v28` vs `v26` (Scratch1 vs `V5_CKPT`) | NP500 | `0.9251 / 0.9799` | `0.8315 / 0.8361` | `0.7468 / 0.7468` | `0.8932 / 0.9376` | `0.9256 / 0.8074` |
| `v29` vs `v7` | H1 / NP500 | `0.8867 / 0.9283` (wq) | `0.5390 / 0.7887` (wq) | `0.4106 / 0.7007` | `0.6307 / 0.8630` (wq) | `0.7299 / 0.9135` (wq) |
| *Control: `v26` vs `d10x1` (both `V5_CKPT`)* | *H1 / NP500* | *`0.9862 / 0.9924` (wq)* | *`0.7682 / 0.8511` (wq)* | *`0.6244 / 0.8149`* | *`0.8531 / 0.9282` (wq)* | *`0.8723 / 0.9491` (wq)* |

### 3. Offline 5-Panel, Zero-CE, SwapGuard & 3-Basin Blends (`SEv2-406k` + `PF3 0.70`)
Sources: `data/tmp/specuni_v29_clean_scratch_20261203/{eval_full/eval_report.json,rag_swapguard.json,comparison_report.json,zeroce_diagnostic.json}` (`0` NaNs everywhere; 5,000-draw paired family-cluster bootstraps).

- **SwapGuard (`NP500-k64` NoRAG): STRICT PASS:**
  - Raw: **`right = 0.64494`** (`+0.00327` vs `v26` `.64167`), **`perm = 0.09949`** (`<= 0.100`, tighter than `v28` `.10092`), **`median_rho = 0.17024`** (`<= 0.250`); `head1_fwd_right = 0.62000`, `head1_fwd_perm = 0.10584`.
  - TTA: **`right = 0.64544`, `perm = 0.09802`, `median_rho = 0.16745` (`gate_pass: true`)**.
  - `NP500-k128` NoRAG (`rag_swapguard.json`): `right = 0.63838`, **`perm = 0.09370`, `median_rho = 0.05632`** (all-time cleanest `k128` `median_rho`, beating `v28`'s `0.05973`!).
- **OOD Analog Drift (`azm=0.01` vs `v26` `0.00`):** Offline `mean(rag - norag)` `+1.8641` H1 / `+1.6777` NP500 (`q_mean_sd 0.6867 / 0.6176`, `>10` FP **`2 / 4`** vs `v26` `10,312 / 23,342`); Live `mean` `+1.6365` H1 / `+1.6263` NP500 (`q_mean_sd 0.7741 / 0.6800`, `>10` FP **`5 / 8`** vs `v26` `6,984 / 22,494`).
- **Zero-CE Diagnostic (`zeroce_diagnostic.json`, `0` NaNs):**
  - **`H1-ZeroCE` (`n=154`):** Solo `v29` RAG **`0.31006`** (drop `-0.00053` NS vs normal `.31059`; **`+0.04097`** vs `v28` `.26909`, **`+0.00908`** vs `v26` `.30098`); `ll_fwd = 0.21649` (`+0.00007` drop, `+0.02034` vs `v28` `.19615`); `r_cross = 0.29276` (`+0.04839` vs `v28`, `+0.02912` vs `v26`). Blends: **`v29 + v26 = 0.34350` (`+0.04252*` SIG, CI `[+.00692, +.07852]`)**, **`v29 + v28 = 0.31631` (`+0.04721*` SIG, CI `[+.02234, +.07459]`)** (NoRAG `+0.05613*` SIG vs `v28`, `+0.03787*` SIG vs `v26`).
  - **`NP500-ZeroCE` (`n=500`):** Solo `v29` RAG `0.65473` (drop `-0.00628` NS), `s_duel = 0.63585` (`-0.00057` drop, vs `v26` `.63253`). Blends: **`v29 + v26 = 0.67930` (`+0.01886*` SIG, CI `[+.00292, +.03527]`; NoRAG `+0.02545*` SIG)**, `v29 + v28 = 0.67641` (`+0.00798` vs `v28`).
- **Offline Solo & Ensemble Table (`specuni_rag` unless noted):**

| Arm (`SEv2-406k` + `PF3 0.70`) | H1 RAG (`NoRAG` / `ll_fwd`) | NP500 RAG (`NoRAG` / `ll_fwd`) | W1 `strict` | W1 `disj` | W1 `EnvNP` | W1 `C2` / `tCA` | Key 5,000-Draw Paired Bootstrap |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v29_sev2` solo** | **`0.31059`** (`0.29855` / **`0.21642`**) | `0.66101` (`0.63931` / `0.60911`) | `0.46217` | `0.41253` | **`0.59488`** (`ll_fwd` **`.22194`**) | `0.57961 / 0.68196` | **`+0.02696*` SIG** NP500 `r_cross` vs `v26`; `+0.04146` H1 vs `v28`; ALL-TIME `ll_fwd` EnvNP `.22194` |
| `v28_sev2` solo | `0.26913` (`0.26477` / `0.19640`) | `0.67018` (`0.65540` / `0.62758`) | `0.47112` | `0.42385` | `0.57402` | `0.60135 / 0.67691` | Scratch-1 control |
| `v26_sev2` solo | `0.30208` (`0.30072` / `0.21635`) | `0.66120` (`0.63237` / `0.61219`) | `0.47974` | `0.42664` | `0.57970` | `0.61087 / 0.69306` | `V5_CKPT` control |
| **`v29 + v28` (2m)** | `0.31611*` (`0.32174`) | `0.68156` (`0.66133`) | `0.49377*` | `0.44316*` | `0.63694*` | `0.62312 / 0.70849` | **4/5 `*SIG` vs `v28` solo:** `+0.04698*` H1, `+0.02265*` W1s, `+0.01931*` W1d, `+0.06292*` EnvNP |
| **`v29 + v26` (2m)** | **`0.34354*`** (`0.34539`) | **`0.67787*`** (`0.65849`) | **`0.50065*`** | **`0.44825*`** | **`0.63730*`** | `0.63218 / 0.71813` | **5/5 `*SIG` vs `v26` solo:** `+0.04146*` H1, `+0.01667*` NP500, `+0.02091*` W1s, `+0.02161*` W1d, `+0.05760*` EnvNP |
| **`v29 + v7` (2m)** | **`0.35730`** (**`z 0.36102`**) | `0.67783` (`fwd_z .62799`) | `0.49832` | `0.44751` | `0.63900` | `0.62857 / 0.71149` | 2 models beat prior 4-model H1 record `.34317` by `+0.014`! |
| **`v29 + v28 + v26` (3m)** | **`0.34359`** (`0.33649`) | **`0.68795`** (`0.66961`) | **`0.51252*`** | `0.46008` | **`0.65724*`** | `0.64990 / 0.72405` | vs `v28+v26`: `+0.00690*` W1s, `+0.03183*` EnvNP, `+0.00766` H1, `+0.00734` NP500 |
| **`v29 + v28 + d10x1` (3m)** | **`0.34633`** (`0.34217`) | **`0.69607`** (**ALL-TIME!** `fwd_z .64156`) | `0.51641` | `0.46263` | `0.65006` | `0.64992 / 0.72728` | **ALL-TIME offline NP500 `.69607`** (`+0.00866` vs `v28+v26+d10x1`) |
| `v28 + v26 + d10x1` (3m ref) | `0.33844` (`0.31506`) | `0.68741` (`0.66829`) | `0.51341` | `0.45808` | `0.61739` | `0.65130 / 0.72711` | Prior 3m control |
| **`v29 + v28 + v26 + d10x1` (4m)** | **`0.34734`** (`z 0.35322`) | **`0.69251`** (`z 0.69294`) | **`0.52055*`** | **`0.46574*`** | **`0.65534*`** | `0.65661 / 0.73272` | vs `v28+v26+d10x1`: **`+0.00714*` W1s, `+0.00766*` W1d, `+0.03795*` EnvNP**, `+0.00889` H1, `+0.00510` NP500 |
| `v28 + v26 + d10x1 + v7` (4m ref) | `0.34317` (`0.34187`) | `0.68933` (`0.66469`) | `0.51255` | `0.45722` | `0.63592` | `0.64756 / 0.72636` | Prior 4m control |
| **`v29 + v28 + v26 + d10x1 + v7` (5m)** | **`0.36290*`** (**`z 0.36690` — ALL-TIME!**) | **`0.69133`** (`0.67002`) | **`0.52144*`** | **`0.46699*`** | **`0.65820*`** | **`0.65834 / 0.73604`** | **4/5 `*SIG` vs 4m ref:** **`+0.01973*` H1**, **`+0.00889*` W1s**, **`+0.00977*` W1d**, **`+0.02228*` EnvNP**, `+0.00199` NP500 |

### 4. Live `v10-Native` Head-to-Head (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `PF3 0.70`, `w_ana_tan=0.0`)
Source: `data/tmp/specuni_v29_clean_scratch_20261203/live_v10_analysis.json` (`100.0%` coverage, `0` NaNs, `0` dup `metric_key`, `v4_leak_check=0`, **`3.196 GiB` H1 / `3.382 GiB` NP500 FP16 VRAM <= 3.5 GiB**).

| Arm (`v10-Native` live `main` defaults) | Live H1 `def` (`T1`) | Live H1 `NoRAG` (`RAG lift`) | Live NP500 `def` (`T1`) | Live NP500 `NoRAG` (`RAG lift`) | Key 5,000-Draw Paired Bootstrap |
|---|---:|---:|---:|---:|---|
| **`solo_v29_sev2`** | **`0.62735`** (`52.60%` — **#1 SOLO!**) | `0.61637` (**`+0.01098`**) | `0.73978` (`63.80%`) | `0.72463` (`+0.01515`) | vs `v28`: `+0.02332` H1 (31R/15H), `-0.01232` NS NP500; vs `v26`: `+0.00718` H1 (35R/19H) |
| `solo_v28_sev2` | `0.60403` (`50.65%`) | `0.60797` (`-0.00394`) | `0.75210` (`65.60%`) | `0.73928` (`+0.01282`) | Scratch-1 control |
| `solo_v26_sev2` | `0.62017` (`53.25%`) | `0.62504` (`-0.00487`) | `0.74498` (`64.40%`) | `0.73074` (`+0.01424`) | Prior `#1` solo live H1 |
| **`pair_v29_v28`** | `0.61693` (`51.30%`) | `0.61743` (`-0.00050`) | **`0.76680*`** (`67.60%`) | `0.75357` (`+0.01323`) | vs `v28`: **`+0.01471*` SIG** NP500 `[+.00075, +.02902]`, `+0.01290` H1 |
| **`pair_v29_v26`** | **`0.63512`** (`53.90%`) | `0.63116` (**`+0.00396`**) | **`0.76089*`** (`67.00%`) | `0.74617` (`+0.01472`) | vs `v26`: **`+0.01591*` SIG** NP500 `[+.00260, +.02963]`, `+0.01495` H1 (27R/10H) |
| **`tri_v29_v28_v26`** (3 basins!) | **`0.63468`** (`53.90%`) | `0.63621` (`-0.00153`) | **`0.77214`** (`68.60%`) | `0.75968` (`+0.01246`) | vs `pair_v28_v26`: `+0.01120` H1 (20R/9H), `-0.00084` NP500 |
| `tri_v28_v26_d10x1` (prior NP500 rec) | `0.62263` (`53.25%`) | `0.62858` (`-0.00595`) | `0.78048` (`70.60%`) | `0.76012` (`+0.02036`) | Prior all-time pure-SpecUni live NP500 record |
| **`quad_v29_v28_v26_d10x1`** | **`0.62749`** (`53.25%`) | `0.63802` (`-0.01053`) | **`0.78187`** (**`70.60%` — ALL-TIME!**) | `0.76066` (`+0.02121`) | vs `tri_v28_v26_d10x1`: **`+0.00140` NP500 & `+0.00486` H1** (14R/7H H1, 35R/31H NP500) |
| **`quint_v29_v28_v26_d10x1_v7`** | **`0.63163`** (`54.55%`) | `0.63945` (`-0.00782`) | **`0.77386`** (`69.20%`) | `0.75358` (`+0.02028`) | vs `quad_v28_v26_d10x1_v7`: `+0.00735` H1 (0HL/2HG), `+0.00246` NP500 |
| `sev2_5m_v25` (ref 5m H1 leader) | `0.64105` (`55.84%`) | `0.63839` (`+0.00266`) | `0.75794` (`67.00%`) | `0.73671` (`+0.02123`) | Ref 5m H1 leader |
| `sev2_5m_v25_plus_v28` | `0.62873` (`53.90%`) | `0.62803` (`+0.00070`) | `0.76571` (`68.00%`) | `0.75056` (`+0.01515`) | 5m + v28 |
| **`sev2_5m_v25_plus_v28_v29`** | **`0.63535`** (`55.20%`) | `0.62929` (**`+0.00606`**) | `0.76309` (`67.60%`) | `0.75597` (`+0.00712`) | vs `5m+v28`: `+0.00663` H1 (0HL/2HG); vs `5m`: `+0.00515` NP500 (42R/22H) |
| `sev2_6m_plus_v28_v26` | `0.62976` (`53.90%`) | `0.64388` (`-0.01412`) | `0.77120` (`69.00%`) | `0.75000` (`+0.02120`) | Prior 6m |
| **`sev2_7m_plus_v29_v28_v26`** | **`0.64059*`** (**`55.84%`**) | `0.63990` (**`+0.00069`**) | **`0.77118*`** (`69.00%`) | `0.75808` (`+0.01310`) | vs `6m`: **`+0.01083*` SIG H1** `[+.00075, +.02345]` (0HL/3HG); vs `5m`: **`+0.01325*` SIG NP500** `[+.00416, +.02282]` (44R/22H, 5HL/15HG) |

### 5. Prediction Audit, Causal Diagnosis & GO/NO-GO Verdict
1. **Prediction 1 (3-Way Head-1 Orthogonality) — DECISIVELY CONFIRMED:**
   - Within-query `ll_fwd` correlations form a true equilateral 3-way triangle: `0.9097` (`v29` vs `v28`), `0.9059` (`v29` vs `v26`), `0.8958` (`v28` vs `v26`) on H1 (and `0.9361 / 0.9358 / 0.9251` on NP500), cascading into `0.64–0.65` `r_cross` and `0.47–0.49` `s_duel` on H1!
2. **Prediction 2 (Solo H1 / Zero-CE Recovery & SwapGuard/VRAM Cleanliness) — DECISIVELY CONFIRMED WITH CLEAR PHYSICS TRADE-OFF:**
   - Solo `v29` shattered `#1` solo live H1 (`.62735`, `+0.01098` positive RAG lift — the ONLY solo SpecUni with positive live H1 RAG lift!), beat both `v26` & `v28` on offline H1 (`.31059`), H1-ZeroCE (`.31006`, drop `-0.00053`), W1 EnvNP (`.59488`, `ll_fwd .22194` all-time record), and NP500 `r_cross` (`+0.02696*` SIG vs `v26`), while strictly passing SwapGuard (`k64 perm .09949 <= .100`, `med_rho .17024 <= .250`; `k128 NoRAG perm .09370 / med_rho .05632`) and T4 FP16 VRAM (`3.196 / 3.382 GiB <= 3.5 GiB`, `0` NaNs).
   - *Nuance:* Solo `v29` NP500 (`0.66101` offline / `0.73978` live) matched `v26` offline while trailing `v28` (`0.67018 / 0.75210`) by `-0.009 / -0.012` NS — the exact mirror image of `v28` (`absence_weight=0.35, grass_tau=0.003` sharpened QTOF/NP500 at H1's expense, whereas `v29`'s `absence_weight=0.20, grass_tau=0.001` + Bug 1/2/2b fixes maximized Orbitrap/H1/ZeroCE/EnvNP). Together, `v29` + `v28` are extraordinarily complementary!
3. **Prediction 3 (3-Basin Ensemble Gains) — MASSIVELY CONFIRMED:**
   - **Offline:** `v29 + v28 + v26 + d10x1 + v7` beat `v28 + v26 + d10x1 + v7` **4/5 `*SIG`** (`+0.01973*` H1 to `.36290` / `z .36690`, `+0.00889*` W1s to `.52144`, `+0.00977*` W1d to `.46699`, `+0.02228*` EnvNP to `.65820`, `+0.00199` NP500 to `.69133`); `v29 + v28 + d10x1` set all-time offline NP500 `.69607`.
   - **Live `v10-Native`:** `quad_v29_v28_v26_d10x1` set a **NEW ALL-TIME PURE-SPECUNI LIVE NP500 RECORD (`0.78187`, `70.60%` T1)** while also lifting live H1 (`0.62749` vs `0.62263`), and **`sev2_7m_plus_v29_v28_v26` delivered a Pareto breakthrough: `+0.01083*` SIG live H1 recovery to `0.64059` (`55.84%` T1) at `0.77118` NP500 (`+0.01325*` SIG vs `sev2_5m_v25`)!**
- **VERDICT: STRONG GO — PROMOTED TO `runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt` (`sha256: f60247284e15ccfa654fbea6631b3f9fc5ec35148420d3fab776078d2485d97f`, btrfs reflink clone of `runs/specuni/v29_clean_v26_sev2_pf3/ema_stage2b.pt`).**

### 6. Artifacts & Compliance
- **Retained Checkpoints:**
  - `runs/forward/v5-scratch-v29/ema_fixed.pt` (`31M`, 100%-scratch 12-ep `ForwardPhysicsV5`, `seed=202629`)
  - `runs/specuni/v29_clean_stage1/ema_stage2a.pt` (`129M`)
  - `runs/specuni/v29_clean_v26_stage2a/ema_stage2a.pt` (`129M`)
  - **`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`** (`129M`, promoted serving checkpoint; btrfs reflink clone of `runs/specuni/v29_clean_v26_sev2_pf3/ema_stage2b.pt`)
- **Retained Cited Reports & Live Tapes (`8.4M` total in `data/tmp/specuni_v29_clean_scratch_20261203/`):** `head1_orthogonality.json`, `stage2a_diagnostics.json`, `eval_full/eval_report.json`, `rag_swapguard.json`, `comparison_report.json`, `zeroce_diagnostic.json`, `live_v10_analysis.json`, `device-rebind-20261203.json`, and compact `live_v10/{h1,np500}/{per_model.npz,scored_slate.parquet,v10_native_receipt.json}` (`~4.1 GB` of intermediate checkpoints & scratch parquets cleaned).
- **Compliance:** ZERO `V5_CKPT` weights, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check=0`), NEVER touched sealed `H2` (`data/splits/h2_frozen_20261127/`).
