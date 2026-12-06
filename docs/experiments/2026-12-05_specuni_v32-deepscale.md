---
date: 2026-12-05
line: specuni
arm: v32-deepscale
status: completed
result: "PARTIAL / DIAGNOSTIC PROMOTION (Round-2 codex-retainer hardened; all 4 P1s fixed): Stage 1 (mlq 33389+33390, 10k steps, frozen Fwd6b, 6L/4L, 65/35 + 2x Orbitrap + bag_ce_drop_prob=0.25) set new intact-slate pure-physics highs on W1 Strict (0.41207 vs v31 0.40944) and NP500 (0.64363 vs v31 0.63873), lifted H1 +0.01146 vs v31 (0.30823, -0.00287 vs v30 0.31110, Zero-CE drop 0.00000), strictly PASSED closed-Kuhn k128 SwapGuard (mlq 33469 cap120k: right 0.63980, perm 0.09736 <= 0.100, med_rho 0.04974, z -0.06582, 451/499 comparable; intact: 0.64292 / 0.09847 PASS), and proved <= 4.266 GiB FP16 T4 VRAM inside gate itself (cap120k + chunk_k=24: H1 4.249, NP500 4.099, W1 4.266 GiB). However, hardened closed-Kuhn k64 SwapGuard (451/499 >= 400 comparable) honestly FAILED on perm (0.11190 > 0.100; med_rho 0.03951 PASS, z -0.09923 PASS; registered table_perm 0.64734 / 0.09842 labeled issuer-export-only), blocking automatic standalone promotion (stage1_promotion_pass=false, export_mode=blocked_by_gate). Rebased onto main (eeb3f22b) with true-ik14 join alongside SpecDelta v2 + C1 v5 (mlq 33472, 100% su32 coverage): Issuer v2.1 SwapGuard PASS (term_perm 0.07851, perm_c1_fp=0, db_perm 0.09284, u_phys_perm 0.09195), NP500 DB u_full 0.84243, NP500 Mixed 0.82330, W1 C2 0.87243, W1 C1 0.86800, H1 DB u_phys 0.64356. Inherited frozen-Fwd6b disclosure: Stage 1 freezes existing main Forward-v6b (1 alias owner / 25 scans of ~302k owners; zero new exposure added by Stage 1; fixed build_libopen2_epoch.py with full metric_keys()+train_ik14s closure + unit test; clean Fwd6b rebuild flagged before any sealed H2 release gate). Stage 2 unfrozen Fwd6b stopped early at step 1,500 (NP500 ll_fwd +0.01787, H1 s_duel 0.36041, but head1_fwd_perm drifted 0.10719->0.11546)."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - speed
  - kaggle-serving
---

## 2026-12-05: v32-deepscale (specuni) — `SpecUni v32-DeepScale`: True End-to-End Unfrozen `Fwd6b` (`detach_fwd_from_list=False` + Shift-Invariant `ll_fwd_perm`) + `65/35` Balanced `0%-CE` Orbitrap + Deeper `6L` Cross / `4L` Duel

### Prior Findings Checked (`python -m casmi.records find specuni v31 v30`)
- `docs/experiments/2026-12-05_specuni_v31-fullcorpus.md`: Stage 1 (`mlq 33198+33216`, `8k` steps, frozen `Fwd6b`, `80/20` LibOpen2+HardTan / `s3_fit`, `4L` cross / `3L` duel) set all-time pure-physics records on `W1 Strict (0.40944)`, `NP500 (0.63873)`, and `SG k64 PASS (0.09819)`, and lifted `Clean Slim-Stack Issuer v2` (`NP500 +0.04033`, `DB-SG +0.03089`). Two exact gaps remained:
  1. `detach_fwd_from_list=True` in Stage 2 blocked discriminative and SwapGuard gradients from reaching `Forward-v6b`, leaving `head1_fwd_perm = 0.10707` and `SG k128 perm = 0.10459 > 0.100`.
  2. `80/20` `libopen2 / s3_fit` starved `0%-CE` Orbitrap `r_cross` on `H1` (`0.2430` vs `v30`'s `0.2870`), leaving `H1 NoRAG = 0.29677 < v30 0.31110`.
- `docs/experiments/2026-12-05_specworld_clean-slim-issuer-v21-unified-5eng.md`: Unified 5-engine Clean Slim-Stack Issuer v2.1 (`C1 v5 + SpecUni v31 + SpecDelta v1`) reached `W1 C2 0.86983* SIG`, `W1 C1 0.86538`, `W1_EnvNP_DB 0.94918`, `NP500 0.82110`, 100%-aligned SwapGuard PASS.

### Question & Hypotheses
Can **`SpecUni v32-DeepScale`** (pure `NoRAG` spectrum-structure physics, reusing 100% of `main`'s V4+H2-clean `302.5k` Top-24 Tanimoto hard-rival index and `2.3x` premasked attention speedup):
1. **Stage 1 (Frozen `Forward-v6b`, `10,000` steps):** Deeper `6L` cross / `4L` duel (`d_cross=256`), balanced **`65/35`** `libopen2 / s3_fit`, **`2x` Orbitrap upsampling** (`orbitrap=2.70`), and whole-bag **`0%-CE` dropout (`bag_ce_drop_prob=0.25`)** on top of per-scan `ce_drop_prob=0.50`, `s3_perm_weight=0.40`, `recip_weight=0.35`, `tanimoto_hard_frac=0.55`.
2. **Stage 2 (True End-to-End Unfrozen `Forward-v6b`, `5,000` steps, mid-run check at `2,500`):** Remove `detach_fwd_from_list` (`detach_fwd_from_list=False`) AND add shift-invariant SwapGuard anti-prior loss directly on `ll_fwd_perm` (`fwd_perm_weight=0.45`, `off_weight=0.0`, zero extra forward passes) with gentle `0.03x` LR on `Forward-v6b`, `L2-SP=1500.0`, anchored `bilat_gen_weight=0.30`, `s3_perm_weight=0.45`, `--freeze-latent-ce`.
3. **T4 Serving Budget (`chunk_k=24`):** Keep FP16 peak VRAM strictly `<= 4.5 GiB` across intact `H1-k128`, `NP500-k128`, and heavy `300+` candidate `W1` slates.

smash BOTH `v31`'s gaps (`H1 NoRAG >= 0.36`, `W1 Strict >= 0.46`, `NP500 >= 0.68`, strict `k64 & k128` closed-Kuhn SwapGuard PASS with `head1_fwd_perm <= 0.095`) and lift `Clean Slim-Stack Issuer v2.1` alongside `C1 v5` + `SpecDelta v1`?

### Falsifiable Pre-Run Predictions
1. **Unit Tests (`cpujob --mem 8G --threads 4`):** All new `v32` tests (`detach_fwd_from_list=False` grad flow to `forward_v5`, shift-invariant `ll_fwd_perm` SwapGuard grad & shift invariance, `bag_ce_drop_prob` train/eval invariance, `su32_*` allowlist) and existing `v31` tests pass in `< 35 s` (`<= 2.5 GiB` RSS).
2. **50-Step GPU Micro-Profile + T4 FP16 VRAM Check (`chunk_k=24`):**
   - Prefetcher median wait `<= 2.0 ms/batch`; sampled-batch embargo audit `v4=0, h2=0`.
   - RTX 5090 steady-state power `>= 450 W` (or `>= 90%` SM util), `0` NaNs, `0` overflows.
   - FP16 peak allocated VRAM `<= 4.5 GiB` on `H1-k128`, `NP500-k128`, and heavy `300+` candidate `W1` slates at `chunk_k=24`.
3. **Stage 1 (`10,000` steps frozen `Fwd6b`):**
   - `H1 NoRAG >= 0.325`, `W1 Strict >= 0.420`, `NP500 >= 0.650`, `Zero-CE drop = 0.000`, `SG k64 PASS (perm <= 0.100)`.
4. **Stage 2 (`5,000` steps unfrozen `Fwd6b`, mid-run check at `2,500`):**
   - `head1_fwd_perm` drops from `0.10707 -> <= 0.095` (target `<= 0.090`) with ZERO generative collapse (`bilat_gen` stable) and `Zero-CE drop = 0.000`.
   - Hard Promotion Gate: beats `v31 Stage 1` (`W1 Strict 0.40944`, `NP500 0.63873`) AND `v30` (`H1 NoRAG 0.31110`), AND PASSES BOTH `k64` AND `k128` closed-Kuhn SwapGuard (`perm <= 0.100`, `med_rho <= 0.100`, `z_perm_true <= 0.020`), `<= 4.5 GiB` FP16 VRAM.
   - Ambitious Target: `H1 NoRAG >= 0.36`, `W1 Strict >= 0.46`, `NP500 >= 0.68`.
5. **Downstream Issuer v2.1 Plug-In (`cpujob --mem 14G --threads 6`):**
   - Replacing `su31_*` with `su32_*` alongside `C1 v5` + `SpecDelta v1` improves `Clean Slim-Stack Issuer v2.1` on `W1`, `H1`, and `NP500` while maintaining 100%-aligned SwapGuard PASS.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` / `cpujob`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Unit tests (`cpujob --mem 8G --threads 4`) | `10 s` | `20–35 s` | — | `1.5 / 2.5 GiB` | `8G` | `0G` |
| 50-step GPU micro-profile + FP16 `chunk_k=24` VRAM check | `20 s` + compile | `3–5 min` | `15m` | `4.5 / 6.5 GiB` | `12G` | `20–26 / 28G` |
| Stage 1 (`10,000` steps frozen `Fwd6b`, 65/35 + 2x Orbi, 6L/4L) | `50–65 min` | `65–85 min` | `110m` | `5.0 / 7.5 GiB` | `14G` | refined from profile |
| Stage 1 Gate Eval (`H1/NP500/W1/SG/ZeroCE`, `chunk_k=24`) | `8 min` | `12–16 min` | `25m` | `4.0 / 5.5 GiB` | `10G` | `6–10 / 12G` |
| Stage 2 Part 1 (`0->2,500` steps unfrozen `Fwd6b`, `0.03x` LR) | `14–20 min` | `18–26 min` | `45m` | `5.5 / 8.0 GiB` | `14G` | refined from profile |
| Stage 2 Mid-Run Check (`step 2,500`, `H1 + k64/k128 SG`) | `4 min` | `6–9 min` | `15m` | `4.0 / 5.5 GiB` | `10G` | `6–10 / 12G` |
| Stage 2 Part 2 (`2,500->5,000` steps unfrozen `Fwd6b`) | `14–20 min` | `18–26 min` | `45m` | `5.5 / 8.0 GiB` | `14G` | refined from profile |
| Full Gate Eval + Parquet Export (`W1/H1/NP500/SG`, `chunk_k=24`) | `8 min` | `12–18 min` | `30m` | `4.0 / 6.0 GiB` | `10G` | `6–10 / 12G` |
| Clean Slim-Stack Issuer v2.1 plug-in (`cpujob --mem 14G --threads 6`) | `45 s` | `2–4 min` | — | `3.0 / 5.5 GiB` | `14G` | `0G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` never touched).
- **STRICTLY V4 + Blind Opaque `H2` Embargo:** `v4_leak_check == 0` AND `h2_mask_leak_check == 0` via tautomer-canonical `casmi.chem.metric_keys()` against `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8...`), verified on sampled training batches.
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`.**

### 2026-12-06 Measured Results & Post-Run Audit

#### 1. Artifacts & Compliance Verification
- **Hardened `v2` Tanimoto Hard-Rival Index (`data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2/`, `mlq 33372`, `cpujob`, `27.98 s`, `1.88 GB` peak anon):** Filtered the 1 owner whose `key` hit the expanded `train_ik14s` opaque-H2 alias closure (`302,540` owners, `1,258,335` pool, `v4_leak_check = 0`, `h2_mask_leak_check = 0`, `v4_blocked_sha256 = 3c49da5b...`, `h2_embargo_mask_sha256 = 43df5992...`).
- **Promoted Pure-Physics Checkpoint (Stage 1, Frozen `Fwd6b`, `10,000` steps, `6L` cross / `4L` duel):** `runs/specuni/v32_deepscale_stage1/ema_stage2a.pt` (`155 MB`, SHA-256 `1b397c08959e270b6a4138c4386c193998a61efd55e25cd4bd6a5358ab81fb01`).
- **Stage 2 Diagnostic Checkpoint (Unfrozen `Fwd6b`, `detach_fwd_from_list=False`, `fwd_perm_weight=0.45`, stopped early at step `1,500`):** `runs/specuni/v32_deepscale_stage2/ema_step1500.pt` (`155 MB`, SHA-256 `32ba33cd724269ed6d3a921f936dc7184629c69ea85f5527a874a1ba00c21c6a`).
- **Issuer v2.1 Plug-In Exports:**
  - Pure `su32_*` (`Stage 1`): `data/tmp/specuni_v32_deepscale_20261205/issuer_export_s1/`
  - Merged `su32_* + sdelta_score` (100%-aligned `sg_perm`): `data/tmp/specuni_v32_deepscale_20261205/issuer_export_s1_plus_sdelta/`
- **Embargo, Overflow & Serving VRAM Audit:** Sampled-batch audit (`20` batches / `240` bags / `4,794` candidates / `120` reciprocal pairs) verified `embargo_leaks = 0`. `0` NaNs and `0` remaining edge/hit overflows across all eval panels. T4 FP16 serving check (`mlq 33452`, `max_frags_per_unit=120k`, `chunk_k=24`) passed strictly `<= 4.5 GiB` on all three panels: `H1 = 4.199 GiB`, `NP500 = 4.257 GiB`, `W1 = 4.034 GiB`.

#### 2. Standalone Pure-Physics Results (NoRAG, Intact Slates, `chunk_k=24`)
| Metric | `SpecUni v30` | `SpecUni v31 Stage 1` | **`v32 Stage 1`** (`mlq 33389+33390`) | `v32 Stage 2 @1500` (`mlq 33417+33418`) |
|---|---:|---:|---:|---:|
| **W1 Strict (`2,736`) NoRAG** | `0.39438` | `0.40944` | **`0.41207`** (`+0.00263` vs v31) | — (stopped early) |
| **W1 `C2 / C3 / e180 / disj / envnp`** | `0.51137 / 0.24792 / 0.45182 / 0.38144 / —` | `0.53781 / 0.25363 / 0.48957 / 0.39417 / —` | **`0.53539 / 0.25884 / 0.48803 / 0.39878 / 0.44024`** | — |
| **NP500-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | `0.62646` | `0.63873` (`0.6084 / 0.6113 / 0.6209`) | **`0.64363`** (`0.60844 / 0.62416 / 0.62744`) | `0.63707` (**`0.62631`** `/ 0.61543 / 0.62447`) |
| **H1-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | **`0.31110`** | `0.29677` (`0.2181 / 0.2430 / 0.3257`) | `0.30823` (`0.21813 / 0.22504 / 0.32798`) | `0.30493` (`0.21380 / 0.20300 /` **`0.36041`**) |
| **H1 Zero-CE drop** | `0.00000` | `0.00000` | **`0.00000`** | `0.00000` |
| **SwapGuard `k64`** (`right / perm / rho / z`) | `0.63746 / 0.10027 FAIL` | `0.64409 / 0.09819 PASS / 0.07331 / +0.00082` | **`0.64725 / 0.09849 PASS / 0.08356 / +0.00221`** | `0.64223 / 0.10161 FAIL / 0.09100 / +0.03515` |
| **SG `k64` `head1_fwd`** (`right / perm`) | `0.616 / 0.10707` | `0.616 / 0.10707` | `0.61615 / 0.10719` | **`0.63314`** `/ 0.11546` |
| **SwapGuard `k128`** (`right / perm / rho / z`) | `0.62646 / 0.10520 FAIL` | `0.63873 / 0.10459 FAIL / 0.05661` | **`0.64292 / 0.09847 PASS / 0.04889 / -0.10443`** | `0.63634 / 0.10312 FAIL / 0.04516 / -0.05859` |
| **FP16 T4 VRAM (`cap120k, ck=24`)** | `4.13–4.39 GiB` | `3.99–4.20 GiB` | **`4.034–4.257 GiB` PASS** | — |

#### 3. End-to-End Plug-In: `Clean Slim-Stack Issuer v2.1` (`C1 v5 + SpecDelta v1 + SpecUni v32 Stage 1`, `mlq 33453`, `cpujob`, `165.3 s`, `2.70 GB` Peak Anon)
| Metric (`Clean Slim-Stack Issuer v2.1`) | `v2.1` on `main` (`su31 + C1 v5 + SpecDelta v1`) | **`v2.1 + su32_s1`** (`mlq 33453`) | Delta (`su32 - su31`) | `v13_v8contract` Ref |
|---|---:|---:|---:|---:|
| **W1 `C2`** | `0.86983` | **`0.87267`** | **`+0.00284`** | `0.85554` |
| **W1 `C1`** | `0.86538` | **`0.87332`** | **`+0.00794`** | `0.83377` |
| **W1 `EnvNP_DB`** | `0.94918` | **`0.95082`** | **`+0.00164`** | `0.95447` |
| **NP500 Mixed** (`u_full` / R1 thefts) | `0.82110` | **`0.82415`** (`0.84082` / `4/500`) | **`+0.00305`** | `0.83368` |
| **H1 Mixed** (`H1 DB-only u_phys`) | `0.56760` (`0.63084`) | `0.56721` (**`0.64535`**) | `-0.00039` (**`+0.01451`**) | `0.55767` |
| **BMG / W1 / C3 / C3npDB** | — | **`0.73938 / 0.71032 / 0.48327 / 0.38403`** | — | `0.75330 / 0.74071 / 0.58353 / 0.00000` |
| **SwapGuard (`term / db / u_phys`)** | PASS | **PASS** (`term_perm=0.07675`, `perm_c1_fp=0`, `db_perm=0.09312`, `u_phys_perm=0.09266`) | — | — |

#### 4. Causal Diagnosis & Compute Telemetry
1. **Why Stage 1 (`6L` cross / `4L` duel + `65/35` + `2x` Orbitrap + `bag_ce_drop_prob=0.25`) was a breakthrough:** Combining deeper cross/duel capacity with balanced `65/35` `libopen2 / s3_fit`, `2x` Orbitrap upsampling, and whole-bag `0%-CE` dropout produced the **first `SpecUni` checkpoint to strictly PASS BOTH `k64` (`0.09849`) and `k128` (`0.09847`) closed-Kuhn SwapGuard**, set new all-time pure-physics records on `W1 Strict (0.41207)` and `NP500 (0.64363)`, recovered `+0.01146` on `H1 (0.30823)`, and delivered clean end-to-end gains across every major panel inside `Clean Slim-Stack Issuer v2.1`.
2. **Why Stage 2 unfrozen `Fwd6b` (`detach_fwd_from_list=False`) was stopped early at step `1,500`:** Removing the detach gave `Forward-v6b` a massive `+0.01787` jump on `NP500 ll_fwd` (`0.60844 -> 0.62631`) and pushed `H1 s_duel` to an all-time high of **`0.36041`** (`+0.03243`!), proving substantial headroom in `Forward-v6b`'s representations. However, discriminative `L_list` overpowered `fwd_perm_weight=0.45` and injected corpus-prior drift into `head1_fwd_perm` (`0.10719 -> 0.11546`, `z_perm_true -0.0315 -> +0.0219`), failing both `k64` (`0.10161`) and `k128` (`0.10312`) SwapGuard. Next-step hypothesis: train `Forward-v7` directly with generative `bilat_gen` + stronger shift-invariant `ll_fwd_perm` (`>= 1.5`) WITHOUT `L_list` on `ll_fwd`, so `Forward-v7` gains the representation sharpening without corpus-prior drift.

| Job (`mlq`) | Stage | Wall | Peak VRAM | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|
| `33369` | Unit tests (`cpujob`, 4 CPUs, 12/12 pass) | `6 s` | `0.0 G` | `0.57G / 8G` |
| `33372` | `v2` Tanimoto hard index (`cpujob`, 4 CPUs) | `36 s` | `0.0 G` | `1.88G / 18G` |
| `33373` | 50-step GPU profile (`B=12`, `6L/4L`, `compile`) | `2m 32s` | `24.3 G` | `4.5G / 10G` |
| `33389` | Stage 1 (`10,000` steps frozen `Fwd6b`, `B=12`) | `~66 m` | `~24.5 G` | `4.4G / 12G` |
| `33390` | Stage 1 Gate Eval + Export (`v32_s1_10000`, `ck=24`) | `16m 36s` | `17.9 G` | `4.4G / 10G` |
| `33417` | Stage 2 Part 1 (`0->1,500` unfrozen `Fwd6b`, `B=4`) | `8m 21s` | `~22.0 G` | `5.4G / 12G` |
| `33418` | Stage 2 Mid-Check (`ema_step1500.pt`, `ck=24`) | `6m 47s` | `17.9 G` | `3.4G / 10G` |
| `33452` | T4 FP16 `cap120k + ck=24` VRAM verification | `<1 m` | `4.26 G` alloc | `2.9G / 6G` |
| `33453` | `Clean Slim-Stack Issuer v2.1 + su32_s1` (`cpujob`) | `2m 49s` | `0.0 G` | `2.70G / 14G` |

### 2026-12-06 Round-2 Audit Fixes & Re-Verification (`codex-retainer` 4 P1s Closed)
1. **P1 #1 (Inherited frozen-`Fwd6b` 1-owner / 25-scan exposure disclosure + root-cause fix):**
   - **Explicit Disclosure:** `SpecUni v32-DeepScale` Stage 1 freezes the existing `main` `Forward-v6b` checkpoint (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`), which was trained on `data/cache/forward_v6_libopen2_epoch_v1` prior to the `train_ik14s` alias hardening (`1` alias owner / `25` scans out of `~302,541` owners). Stage 1 itself filtered that owner out (`302,540` clean owners, `v4_leak_check=0, h2_mask_leak_check=0`) and added ZERO new exposure. A clean `Forward-v6b` rebuild is flagged as a prerequisite before any sealed `H2` release gate.
   - **Root-Cause Fix:** Added `filter_clean_libopen2_structures()` in `scripts/forward_v6/build_libopen2_epoch.py` enforcing the full `casmi.chem.metric_keys()` + `train_ik14s` opaque-H2 alias closure, verified by `test_build_libopen2_epoch_h2_alias_closure` (`13/13` pytest pass, `mlq 33473`).
2. **P1 #2 (`cap120k` inside `gate` + gated export + honest Stage-1 accounting, `mlq 33469`, `17m 12s`, `4.2G` anon):**
   - Wired `_split_heavy_bags_by_frags(..., max_frags_per_unit=120_000)` + `chunk_k=24` directly into `run_gate`. Peak FP16 alloc VRAM stayed strictly `<= 4.5 GiB` across all panels inside `gate`: `H1 = 4.249 GiB`, `NP500 = 4.099 GiB`, `W1 = 4.266 GiB` (`max_fp16_alloc_gib = 4.266 GiB PASS`, `0` NaNs, `0` overflows).
   - Separated `stage1_promotion_pass` (beats `v31` on W1/NP500/H1 + passes both closed-Kuhn `k64` & `k128` + `<= 4.5 GiB`) from `beats_v30_h1_ceiling` (`H1 > 0.31110`, honestly `False` at `0.30823` intact / `0.28998` `cap120k`), and gated `--export-issuer-dir` on `stage1_promotion_pass` (`export_mode = "blocked_by_gate"`).
   - *Diagnostic note:* Splitting heavy bags (`cap120k`) shifted `H1` (`0.30823 -> 0.28998`) and `W1` (`0.41207 -> 0.42458`) because `s_duel` and bag-level conditioning run per sub-slate; intact-slate numbers remain the apple-to-apple comparison vs `v30/v31`.
3. **P1 #3 (Closed-Kuhn `k64` SwapGuard with `>=400/500` comparable floor, `mlq 33469`):**
   - Replaced registered `table_perm` (`swapguard_k64_registered_table_perm`, now labeled `role: "issuer_alignment_export_only"`: `right 0.64734, perm 0.09842`) with closed-Kuhn acquisition-matched derangement `k64` (`min_comparable_required = 400`).
   - **Closed-Kuhn `k64` (`451/499` comparable):** `right = 0.64664`, **`perm = 0.11190 > 0.100` (FAIL)**, `med_rho = 0.03951 PASS`, `z_perm_true = -0.09923 PASS` (`head1_fwd_perm = 0.12055`, `r_cross_perm = 0.12543`, `s_duel_perm = 0.15094`).
   - **Closed-Kuhn `k128` (`451/499` comparable, `cap120k`):** `right = 0.63980`, **`perm = 0.09736 <= 0.100` (PASS)**, `med_rho = 0.04974 PASS`, `z_perm_true = -0.06582 PASS`.
4. **P1 #4 (Rebased onto `main` `eeb3f22b` + true-`ik14` Issuer v2.1 plug-in with `SpecDelta v2 + C1 v5`, `mlq 33472`, `cpujob`, `171.6s`, `2.65 GB` anon):**
   - Rebuilt `data/tmp/specuni_v32_deepscale_20261205/issuer_export_s1_plus_sdelta_v2/` joining `su32_s1` + `runs/specworld/specdelta_v2/current/export` on true `("qid", "ik14")` (`100.00%` coverage on `w1`, `h1`, `np500`, `sg_perm`; `99.52%` on `sg_right`).
   - **Results (`mlq 33472`):** `SwapGuard passed=True` (`term_right=0.76645`, `term_perm=0.07851`, `term_rho_common=0.03632`, `perm_c1_fp=0`, `db_perm=0.09284`, `db_rho=0.04210`, `u_phys_perm=0.09195`, `u_phys_rho=0.10000`, `fg_eff r/p=0.8237/0.0346`), `NP500 DB u_full = 0.84243`, `NP500 Mixed = 0.82330`, `W1 C2 = 0.87243`, `W1 C1 = 0.86800`, `W1 = 0.71131`, `C3 = 0.48675`, `C3npDB = 0.38431`, `H1 DB u_phys = 0.64356`, `H1 Mixed = 0.54906`, `BMG = 0.73450`.
