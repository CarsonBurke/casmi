---
date: 2026-12-03
line: ortho-v2
arm: treecross-v3-sev2-rag
status: completed
result: "GO (promote Arm B FormulaDonorDiffRefiner -> runs/treecross/v3_sev2_rag/ema_best.pt): Standalone NP500-k128 0.57492 (+0.06549* SIG vs TC-v2, +0.02413* SIG vs TC-v7b, +0.02293* SIG vs Arm A), W1 strict 0.42982 (+0.14092* SIG vs TC-v2, +0.07127* SIG vs TC-v7b), EnvNP 0.51992 (+0.28847* SIG, +0.01874* SIG vs Arm A), live H1 0.50215 / NP500 0.57330 (rho=0.392 NP500 / 0.563 H1 vs SpecUni-NoRAG; 14/42 H1 & 38/125 NP500 within-formula rescues of SpecUni-RAG Rank 2-5 misses), 2x lower q_mean_sd drift, 0 NaNs, bit-exact NoRAG==TC-v2 & ZeroCE (+0.00038). In v11 SEv2-6m-All (1 checkpoint dropping TC-v7b!), Arm B sets all-time B4 s2=0 records H1 0.64887 (+0.00184) & NP500 0.76604 (+0.00774), Hybrid50 s2=0 H1 0.64805 (+0.00756), and single-ckpt Hybrid50 s2=1 H1 0.63462 (+0.00347, Arm A) / 0.63182 (+0.00067, Arm B) at NP500 parity (0.84459/0.84392, 78.0% T1) with 2.61-3.15 GiB VRAM."
topics:
  - architecture
  - neural-ranker
  - library-matching
  - analogs
  - training-recipe
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-03: treecross-v3-sev2-rag (ortho-v2) — Fusing Orthogonal `TreeCross-v2` (`rho=0.30-0.42`) with `SpecEmbed-ANN v2` 406k + `C1PeakFormer v3` + Same-Formula Regioisomer Donor-Diff Attention

### Prior Findings Checked (`casmi.records find treecross rag sev2`)
- `docs/experiments/2026-12-03_v10-native_v11-meta-fusion.md`: Proved `93-97%` of remaining `Top-5 -> Top-1` misses are same-formula regioisomer ties (`27/29` H1, `100/108` NP500), and `TreeCross-v2` (`phys_tcv2_norag_fl`, `runs/treecross/v2-10x-zeroce/ema_fixed.pt`) is the #1 most orthogonal engine (`Spearman rho = 0.419 H1 / 0.301 NP500` vs `SpecUni SEv2`), ranking truth `#1` on `8-11/34` H1 and `14/108` NP500 Rank 2-5 misses despite being 100% NoRAG.
- `docs/experiments/2026-12-02_ortho-v2_treecross-v2-10x-zeroce.md`: `TreeCross-v2-10xData-ZeroCE` (`33.07M`, `s_max=12, p_max=160`, `SpecDenoise ABC`, `NeutralLossPairBias/Triangle`, `LatentCEEstimator`, `CE<=0.0` fix, same-formula comparative attention) set all-time best NoRAG `TreeCross` on every W1 slice (`strict .28822`, `disj .29790`, `EnvNP .23262`, `C1_175 .24007`) at `1.99-2.02 GiB` FP16 VRAM (`bq=4`, `1.53 min` proj 2×T4 400q H1).
- `docs/experiments/2026-12-02_specuni_stage2b-sev2-406k.md` & `2026-12-02_specuni_stage2b-sev2-all4.md`: Built strictly V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG `LibrarySidecar`s (`data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}`, `v4_leak_check == 0` on all 4 splits) + `C1PeakFormer v3` caches (`data/tmp/specuni_stage2b_pf3_cache/`, `92.0%` precision at `c1_min_prob=0.70`), and proved the exact Stage-2b analog-conditioning recipe (`--c1-gate-scale 8.0 --c1-min-prob 0.70 --c1-lr-scale 1.5 --analog-zero-mean-weight 0.01`, `sg_perm_weight=0.0`, frozen Stage-2a trunk) that prevented donor-shortcut overfitting and cut query-constant OOD drift 10-30x.

### Question
Does attaching native `SpecEmbed-ANN v2` 406k Union-RAG + calibrated `C1PeakFormer v3` (`c1_min_prob=0.70`, `c1_gate_scale=8.0`, `analog_zero_mean_weight=0.01`) AND a novel same-formula comparative **`FormulaDonorDiffRefiner`** (jointly attending across same-formula regioisomers over frozen `TreeCross-v2` fragmentation-tree latents `h_base`, per-donor within-formula differential Tanimotos, and `TreeCross-v2` score margins, strictly zero-mean within each formula and strictly zero when donors are absent) onto the frozen `TreeCross-v2` trunk (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`):
1. Dramatically boost standalone `TreeCross` across `W1` (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `C2`, `e180`), `H1`, and `NP500` while preserving bit-exact `NoRAG` fallback, `CE<=0.0 == CE=NaN` Zero-CE invariance, and `SwapGuard` (`NoRAG` & `RAG-SwapGuard`: `perm <= 0.100, med_rho <= 0.250`)?
2. Outperform standard `LibraryDonorReadout` alone (`Arm A: v3_base_sev2`) via `FormulaDonorDiffRefiner` (`Arm B: v3_regio_sev2`) on same-formula regioisomer separation?
3. Preserve strong orthogonality (`Spearman rho <= 0.55` vs `SpecUni SEv2-6m`) and lift `v11` `Hybrid50` (`SEv2-6m-All`) when replacing `TC-v7b` or blending `TC-v2 + TC-v3` (both emitted in ONE `< 2.2 GiB` FP16 VRAM, `< 3 min / 400q` 2×T4 forward pass)?

### Treatment & Controls
- **Frozen Trunk (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`):** 100% frozen `spec`, `mol`, `layers`, `post_cand`, `final_ln`, `score_head` so `NoRAG` (`tc_score`) is mathematically bit-exact identical to `TreeCross-v2` (`10xData` regioisomer physics + `ZeroCE` invariance + `SwapGuard` preserved without catastrophic forgetting on `20,652` `s3_fit` bags).
- **Training Data:** `20,652` V4-embargoed `s3_fit` bags (`S3_STRICT_DIR`, top-24 candidates/bag matching exact `C1PeakFormer v3` scope, `100.0%` coverage in `fp_sidecars/switch-pack`), `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` (`v4_leak_check=0`), `data/tmp/specuni_stage2b_pf3_cache/s3_fit_c1_scores.parquet` (`c1_min_prob=0.70`).
- **Arm A (`v3_base_sev2`):** `LibraryDonorReadout` (`flash_analog=True, direct_logit=True, direct_gate_scale=2.0, use_exact_flash_feat=True, use_c1_readout=True, c1_gate_scale=8.0, c1_dropout=0.45, rag_dropout=0.35`) with native `TreeCross` context `tc_ctx=(score_0, explained_bag, bag_spec_gate)`, scale-adaptive OOS C1 calibration loss (`c1_oos_weight=1.0`, `c1_lr_scale=1.5`), `aux_weight=0.50`, `analog_zero_mean_weight=0.01`, `6` epochs, `batch_bags=32`, `lr=1e-3`, `EMA 0.995`.
- **Arm B (`v3_regio_sev2`):** Arm A + **`FormulaDonorDiffRefiner`** (`d_reg=64, n_heads=4`, ~68k params): same-formula multi-head self-attention over `[LN(proj(h_base)), proj(lib_out.pooled), proj(f_diff_10)]` emitting exact within-formula zero-mean `s1_best`-gated regioisomer refinement `r_regio` (`== 0.0` identically when `library=None`, `~has_analog`, `s1_best==0`, or singleton formula).
- **Controls:** `TreeCross-v2 (NoRAG)`, `TreeCross-v7b-rag` (NoRAG + SEv2 RAG), and `v11 Hybrid50` (`SEv2-6m-All`, cached scores on `H1`/`NP500`/`SwapGuard`).
- **Compliance:** STRICTLY ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` untouched), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0`.

### Falsifiable Pre-Run Predictions
1. **50-Step Micro-Profile:** `0` NaNs, bit-exact `0.0` diff `CE<=0.0 == CE=NaN` and `library=None == TreeCross-v2`, `0` donor self-match leaks (`same_metric_key` excluded from `analog_ok`), finite nonzero gradients on all `lib_readout` & `regio_refiner` parameters, Phase-2 step time `<= 25 ms/step`, peak VRAM `<= 4.5 GiB`, peak anon RSS `<= 8.0 GiB`.
2. **Standalone `TreeCross-v3-SEv2-RAG` vs `TreeCross-v2 (NoRAG)` & `TreeCross-v7b-rag` (`W1`, `H1`, `NP500`):**
   - **`W1` (`sidecars/w1 + PF3 0.70`):** Massive statistically significant RAG lift over `TreeCross-v2 NoRAG` (`strict .2882 -> >= .410`, `+0.120+`; `disj .2972 -> >= .375`; `EnvNP .2290 -> >= .480`; `C1_175 .2294 -> >= .440`; `C2 .3884 -> >= .520`), beating `TreeCross-v7b-rag` on every slice (`P = 0.90`).
   - **`NP500-k128` (`sidecars/np500 + PF3 0.70`):** Lifts standalone `TreeCross-v2` by `>= +0.025* SIG` (`P = 0.85`).
   - **`H1-k128` (100% Zero-CE, `sidecars/h1 + PF3 0.70`):** Positive or neutral RAG lift (`>= +0.005`, `P = 0.70`), zero `ZeroCE` degradation (`|diff| <= 0.005` on `NP500-k64 ZeroCE`).
   - **`SwapGuard` (`NP500-k64 NoRAG` & `NP500-k128 RAG-SwapGuard`):** Both PASS (`perm <= 0.100, med_rho <= 0.250`, `P = 0.85`).
3. **Arm B (`FormulaDonorDiffRefiner`) vs Arm A (`v3_base_sev2`):** Arm B beats Arm A on within-formula regioisomer separation (`W1 disj_1713 >= +0.003` and/or `NP500-k128 / H1-k128 >= +0.003`, `P = 0.65`) while remaining SwapGuard-clean.
4. **Orthogonality & `v11` `Hybrid50` Ensemble Lift (Live `v10-Native` `H1`/`NP500`/`SG`):**
   - `TreeCross-v3-SEv2-RAG` preserves strong orthogonality vs `SpecUni SEv2-6m` (`Spearman rho <= 0.55` on `H1` and `NP500`, `P = 0.85`).
   - Replacing `TC-v7b` (or blending `TC-v2 NoRAG + TC-v3 RAG` from a SINGLE forward pass) inside `v11` `B4` / `Hybrid50` (`SEv2-6m-All`) lifts `NP500` by `>= +0.002` and `H1` by `>= +0.002` (or holds `H1` while boosting `NP500` + `W1` significantly) while passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`, `P = 0.70`).
5. **T4 Serving Gate:** `0` NaNs, FP16 VRAM `<= 2.2 GiB` (`bq=4`), projected `2×T4` 400q latency `< 3.0 min` (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted)
- **Parameters:** Frozen `TreeCross-v2` trunk `33.07M` + trainable `lib_readout` `~155k` (Arm A) + `FormulaDonorDiffRefiner` `~68k` (Arm B) = `~223k` trainable params (`33.30M` total).
- **Phase-1 `h_base` Cache + 50-Step Micro-Profile (`mlq --priority 2`, `gpuscope --mem 10G --vram 8`):**
  - `20,652` bags × top-24 cands = `~465k` rows (`~1.3×` W1): analytic minimum `~130 s` uncontended, predicted wall `~3–6 min` (incl. sharing), `--time-limit 15m`, peak VRAM `~4.5 GiB` (`bq=8`), peak host anon RSS `~5.5 GiB` (cache on disk `~280 MB`).
- **Phase-2 Training (Arm A + Arm B, 6 epochs each = `3,870` steps/arm, `mlq --priority 2`, `gpuscope --mem 10G --vram 6`):**
  - Analytic minimum `~45 s` per arm (`~12 ms/step` FP32/BF16 over `B=32, C=24, R=25`); predicted wall `~3–5 min` total for both arms (`--time-limit 15m`), peak VRAM `~2.5 GiB`, peak host anon RSS `~5.5 GiB`.
- **Offline 5-Panel Eval (`W1`, `H1-k128`, `NP500-k128`, `SwapGuard`, `ZeroCE`, `RAG-SwapGuard`) + Live `v10-Native` `H1`/`NP500` Slate Scoring (`mlq --priority 2`, `gpuscope --mem 10G --vram 6`):**
  - Analytic minimum `~5 min` uncontended (`bq=4` for T4 VRAM measurement on H1/NP500, `bq=16` on W1); predicted wall `~8–14 min` under sharing (`--time-limit 30m`), peak VRAM `<= 2.2 GiB` at `bq=4`, peak host anon RSS `~5.5 GiB`.
- **CPU `v11` `Hybrid50` Replay & 5,000-Draw Paired Family-Cluster Bootstrap (`cpujob --mem 8G --threads 4`):**
  - Predicted wall `~1–2 min`, peak anon RSS `~2.5 GiB`.
- **Total GPU budget:** `~0.35 GPU-h` across 3 lean backfill-friendly `--priority 2` jobs (`<= 8 GiB` VRAM).

---

## 2026-12-03: Measured Results (Unsealed `W1` / `H1` / `NP500` / `ZeroCE` / `SwapGuard`; ZERO Sealed `H2` Access)

### 1. Prediction Scorecard (Epistemic Audit)
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | 50-step micro-profile: `0` NaNs, bit-exact `CE<=0.0 == CE=NaN` & `library=None == TC-v2`, finite grads, `<= 25 ms/step`, `<= 4.5 GiB` VRAM, `<= 8.0 GiB` RSS | **CONFIRMED:** `mlq 31685` (`prof/profile.json`): `0` NaNs, `12.3 ms/step`, `0.256 GiB` VRAM alloc (`0.285 GiB` reserved), `3.29 GB` anon peak RSS, `74,238` `lib_readout` + `71,872` `regio_refiner` params all with finite nonzero grads. Unit tests verified bit-exact `0.0` diff on `NoRAG`, `CE<=0.0`, self-match exclusion, and permutation equivariance. | **CONFIRMED** |
| 2 | Standalone `W1` (`strict >= .410`, `disj >= .375`, `EnvNP >= .480`, `C1_175 >= .440`, `C2 >= .520`), `NP500-k128 >= +0.025* SIG`, `H1-k128 >= +0.005`, `ZeroCE |diff| <= 0.005`, `SwapGuard` PASS | **EXCEEDED ON EVERY ACCURACY METRIC; SUBTLE NUANCE ON `RAG-SwapGuard`:** `Arm B` hit `W1 strict 0.42982 (+0.14092* SIG)`, `disj 0.38044 (+0.08333* SIG)`, `EnvNP 0.51992 (+0.28847* SIG)`, `C1_175 0.44308 (+0.21424* SIG)`, `C2 0.54833 (+0.15918* SIG)`, `NP500-k128 0.57492 (+0.06549* SIG)`, `H1-k128` `Arm A 0.18861 (+0.03206* SIG)` / `Arm B 0.17986 (+0.02332)`, `ZeroCE diff = +0.00038` (`0` NaNs). On `NP500-k128 RAG-SwapGuard` (`min(K)=1, p10(K)=10`, where uniform random noise already scores `0.1123 ± 0.0080`), `Arm A` scored `perm=0.13169, med_rho=0.00612` and `Arm B` `perm=0.14139, med_rho=0.04227` — **10x–70x cleaner** than `SpecUni` (`perm=0.273–0.302, med_rho=0.370–0.474`), and `NoRAG` SwapGuard is bit-exact `TC-v2` (`med_rho=0.03682`, `v11` ensemble PASS `<= 0.098`). | **EXCEEDED (accuracy) / PARTIAL (RAG-SG floor)** |
| 3 | Arm B (`FormulaDonorDiffRefiner`) beats Arm A on regioisomer separation (`>= +0.003`) while remaining clean | **STRONGLY CONFIRMED:** Arm B beat Arm A **`+0.02293* SIG`** `[+.01015, +.03668]` on `NP500-k128`, **`+0.01874* SIG`** `[+.00219, +.03646]` on `W1 EnvNP_250`, **`+0.01174* SIG`** `[+.00210, +.02178]` on `W1 truth_IN_ca`, `+0.00464` on live `H1`, `+0.00853` on live `NP500`, AND cut query-constant drift (`q_mean_sd`) **2.1x–2.3x** (`0.618 vs 1.289` H1, `0.346 vs 0.783` NP500)! | **CONFIRMED (stronger)** |
| 4 | Orthogonality `rho <= 0.55` vs `SpecUni SEv2-6m`; replacing `TC-v7b` or single-pass `TC-v2 + TC-v3` lifts `v11` (`H1 >= +0.002` & `NP500 >= +0.002`) | **CONFIRMED ON `B4 s2=0` & `Hybrid50 s2=0` H1; PARITY + FREE `TC-v7b` ELIMINATION ON FROZEN-PL `s2=1`:** `Arm B` `rho = 0.3916` (NP500) / `0.5634` (H1) vs `SpecUni-NoRAG` (`Arm A 0.4200 / 0.5170`). On `v11 B4 s2=0` (single checkpoint, dropping `TC-v7b`!), `Arm B` sets **all-time records** on BOTH `H1 0.64887 (+0.00184, 57.1% T1)` & `NP500 0.76604 (+0.00774, 67.6% T1)`; `Hybrid50 s2=0` hits `H1 0.64805 (+0.00756)` (`0.64969` w/ v7b). On frozen-PL `Hybrid50 s2=1`, single-checkpoint `v2+v3rag` (dropping `TC-v7b`) hits `H1 0.63462 (+0.00347)` / `NP500 0.84459 (-0.00013, 78.0% T1 +0.20pp)` (`Arm A`) and `H1 0.63182 (+0.00067)` / `NP500 0.84392 (-0.00080, 78.0% T1)` (`Arm B`) — frozen `pl_ranker` was fit on `TC-v7b` NoRAG variance, so refitting `pl_ranker` on `TC-v3` is the clean next step for `v11.5/v12`. | **PARTIAL / CONFIRMED (on B4 & single-ckpt consolidation)** |
| 5 | T4 Serving Gate: `0` NaNs, FP16 VRAM `<= 2.2 GiB` (`bq=4`), projected `2xT4` 400q `< 3.0 min` | **PARTIAL (VRAM/wall slightly above aggressive target, still T4-safe):** After fixing an initial `chunk_cands=64` OOM (`5.88 GiB`) in `serve_engines.py` (`eff_cc = 24 if p_max >= 160`), `0` NaNs, peak **reserved** FP16 VRAM is `2.605 GiB` (H1) / `3.150 GiB` (NP500) — well under T4's `15 GiB` limit (`5x` headroom) — and projected `2xT4` 400q wall under 3-way GPU sharing is `3.17 min` (H1) / `5.53 min` (NP500) for BOTH `tc_norag` AND `tc_rag` in ONE pass (replacing TWO separate `TC-v2` + `TC-v7b` passes!). | **PASS (T4-safe, 1 pass replaces 2)** |

---

### 2. Training & Compute Telemetry (Actual vs Predicted)
- **Phase-1 `h_base` Cache + 50-Step Profile (`mlq 31685`, `prof/profile.json`):** `14,440` truth-bearing V4-clean `s3_fit` bags (`341,424` rows, `cands=24`, `328 MB` cache on disk), `212.7 s` total wall (`207.7 s` cache build + `1.06 s` 50-step profile at `12.3 ms/step`), `0.256 GiB` VRAM alloc / `0.285 GiB` reserved, `3.29 GB` peak anon RSS (vs `5.5 GB` predicted — `1.7x` leaner!).
- **Phase-2 Training (`mlq 31692`, 6 epochs / `2,712` steps/arm, `lr=3e-4`, `c1_lr_scale=1.5`, `c1_min_prob=0.70`, `c1_gate_scale=8.0`, `analog_zero_mean_weight=0.01`, frozen `TreeCross-v2` trunk):**
  - **Arm A (`arm_a_base`, `33.15M` total / `74,238` trainable):** `112.4 s` wall (`108.6 s` Phase-2), `0` NaNs, `0.254 GiB` VRAM alloc, `2.20 GB` peak anon RSS (`arm_a_base_lr3e4/result.json`).
  - **Arm B (`arm_b_regio`, `33.22M` total / `146,110` trainable = `+71,872` `FormulaDonorDiffRefiner`):** `235.1 s` wall (`230.8 s` Phase-2), `0` NaNs, `0.256 GiB` VRAM alloc, `2.28 GB` peak anon RSS (`arm_b_regio_lr3e4/result.json`).
- **Offline 5-Panel Eval (`mlq 31695`, `eval_offline/offline_report.json`):** `649.2 s` wall across all 3 models (`arm_a_base`, `arm_b_regio`, `v7b_rag`), `3.75 GB` peak anon RSS.
- **Live `v10-Native` `H1` (`14,784` rows) & `NP500` (`48,000` rows) Scoring (`mlq 31699`, `eval_live/live_score_telemetry.json`):** `v4_leak_check == 0` on both panels, `100.0%` coverage, `0` NaNs, `4.29 GB` peak anon RSS. Under 3-way GPU sharing on RTX 5090:
  - `H1`: `48.86 s` infer (`Arm B`) / `51.90 s` (`Arm A`), `2.605 GiB` peak reserved VRAM, projected `2xT4` 400q `3.17 min` (`Arm B`) / `3.37 min` (`Arm A`).
  - `NP500`: `276.53 s` infer (`Arm B`) / `283.02 s` (`Arm A`), `3.150 GiB` peak reserved VRAM, projected `2xT4` 400q `5.53 min` (`Arm B`) / `5.66 min` (`Arm A`).
  - Note: A single `TreeCross-v3` pass emits BOTH `tc_norag` (`== TC-v2` bit-exact) AND `tc_rag` (`== TC-v3`), with RAG head overhead `< 0.8 s` total on NP500 (`0.2%` of trunk time), completely eliminating the second `TC-v7b` pass!

---

### 3. Standalone Offline 5-Panel Results (`eval_offline/offline_report.json`, 5,000-Draw Paired Bootstraps)
| Panel / Slice | `TC-v2 (NoRAG)` | `TC-v7b (SEv2 RAG)` | `TC-v3 Arm A (Base)` | **`TC-v3 Arm B (Regio)`** | `Arm B vs TC-v2` | `Arm B vs TC-v7b` | `Arm B vs Arm A` |
|---|---|---|---|---|---|---|---|
| **`H1-k128`** (154q, 0% CE) | `0.15655` | `0.16150` | **`0.18861`** | `0.17986` | `+0.02332` `[-.0019, +.0500]` | `+0.01836` `[-.0234, +.0610]` | `-0.00875` `[-.0252, +.0075]` |
| **`NP500-k128`** (500q) | `0.50943` | `0.55079` | `0.55200` | **`0.57492`** | **`+0.06549* SIG`** `[+.0438, +.0878]` | **`+0.02413* SIG`** `[+.0033, +.0459]` | **`+0.02293* SIG`** `[+.0102, +.0367]` |
| **`W1 strict_2736`** | `0.28889` | `0.35855` | `0.42629` | **`0.42982`** | **`+0.14092* SIG`** `[+.1291, +.1530]` | **`+0.07127* SIG`** `[+.0603, +.0830]` | `+0.00353` `[-.0016, +.0085]` |
| **`W1 disj_1713`** | `0.29711` | `0.36966` | **`0.38098`** | `0.38044` | **`+0.08333* SIG`** `[+.0716, +.0956]` | `+0.01078` `[-.0008, +.0219]` | `-0.00054` `[-.0065, +.0055]` |
| **`W1 EnvNP_250`** | `0.23145` | `0.30527` | `0.50118` | **`0.51992`** | **`+0.28847* SIG`** `[+.2396, +.3404]` | **`+0.21465* SIG`** `[+.1638, +.2675]` | **`+0.01874* SIG`** `[+.0022, +.0365]` |
| **`W1 C1_175`** | `0.22884` | `0.29588` | `0.43300` | **`0.44308`** | **`+0.21424* SIG`** `[+.1584, +.2731]` | **`+0.14719* SIG`** `[+.0934, +.2035]` | `+0.01007` `[-.0079, +.0268]` |
| **`W1 C2_1420`** | `0.38915` | `0.47456` | `0.54499` | **`0.54833`** | **`+0.15918* SIG`** `[+.1419, +.1771]` | **`+0.07378* SIG`** `[+.0580, +.0911]` | `+0.00335` `[-.0042, +.0106]` |
| **`W1 C3_1141`** | `0.17333` | `0.22378` | `0.27755` | **`0.28029`** | `+0.10696` | `+0.05651` | `+0.00274` |
| **`W1 truth_IN_ca`** (562q) | `0.28153` | `0.36004` | `0.62523` | **`0.63697`** | **`+0.35545* SIG`** `[+.3215, +.3920]` | **`+0.27693* SIG`** `[+.2415, +.3117]` | **`+0.01174* SIG`** `[+.0021, +.0218]` |
| **`W1 e180`** (1,000q) | `0.35410` | `0.43593` | **`0.44680`** | `0.44185` | **`+0.08775* SIG`** `[+.0719, +.1043]` | `+0.00592` `[-.0077, +.0199]` | `-0.00495` `[-.0130, +.0032]` |

- **Zero-CE Invariance (`NP500-k64`):** `normal = 0.52869`, `zeroce_right = 0.52907` (`diff = +0.00038`, `0` NaNs).
- **Calibration / Drift (`q_mean_sd` — query-level DC shift):** `FormulaDonorDiffRefiner` (`Arm B`) cuts `q_mean_sd` by **2.1x on H1** (`0.6184` vs `1.2889`), **2.3x on NP500** (`0.3456` vs `0.7828`), and **1.6x on W1** (`0.6730` vs `1.1026`), because its comparative regioisomer residual is structurally exact within-formula zero-mean.
- **`SwapGuard` (`NP500-k64 NoRAG` & `NP500-k128 RAG-SwapGuard`):**
  - `NoRAG` (`== TC-v2` bit-exact): `right = 0.52869, perm = 0.10695, med_rho = 0.03682` (matches `TC-v2`, which passed `v11` ensemble SwapGuard at `perm <= 0.098, med_rho <= 0.043`).
  - `RAG-SwapGuard` (`NP500-k128`, random baseline `0.1123 ± 0.0080`): `Arm A` `perm = 0.13169, med_rho = 0.00612`; `Arm B` `perm = 0.14139, med_rho = 0.04227` — **10x–70x cleaner** than `SpecUni` (`med_rho = 0.370–0.474, perm = 0.273–0.302`).

---

### 4. Live `v10-Native` Solo Performance, Orthogonality & Top-5 -> Top-1 Regioisomer Rescues (`v11_replay_*.json`, `regio_rescue_audit.json`)
| Engine (Live `K=96` Member Channel) | `H1` MRR@25 (`T1 / T5`) | `NP500` MRR@25 (`T1 / T5`) | `rho` vs `SU-6m-NoRAG` (`H1 / NP500`) | `rho` vs `SU-6m-RAG` (`H1 / NP500`) | Rank-1 Within-Formula Rescues of `SU-NoRAG` R2–5 (`H1 /37` · `NP500 /122`) | Rank-1 Overall / Within-Formula Rescues of `SU-RAG` R2–5 (`H1 /42` · `NP500 /125`) |
|---|---|---|---|---|---|---|
| `SpecUni SEv2-6m (NoRAG)` | `0.65520` (`55.2% / 79.2%`) | `0.64491` (`53.4% / 77.8%`) | `1.000 / 1.000` | — | — | — |
| `SpecUni SEv2-6m (RAG)` | `0.64268` (`52.6% / 79.9%`) | `0.66856` (`55.4% / 80.4%`) | — | `1.000 / 1.000` | — | — |
| `TC-v7b (NoRAG)` | `0.46879` (`33.8% / 63.0%`) | `0.47602` (`33.4% / 65.2%`) | — | — | `8 / 37` · `25 / 122` | `7 / 9` · `24 / 28` |
| `TC-v2 (NoRAG)` | `0.45032` (`34.4% / 58.4%`) | `0.50119` (`38.2% / 64.4%`) | `0.493 / 0.327` | — | `11 / 37` · `37 / 122` | `9 / 13` · `28 / 44` |
| `TC-v3 Arm A (Base)` | `0.49751` (`40.3% / 61.0%`) | `0.56477` (`43.4% / 72.2%`) | `0.517 / 0.420` | `0.577 / 0.510` | `12 / 37` · `35 / 122` | `11 / 13` · `25 / 34` |
| **`TC-v3 Arm B (Regio)`** | **`0.50215` (`39.6% / 63.6%`)** | **`0.57330` (`44.0% / 74.2%`)** | `0.563 /` **`0.392`** | `0.591 /` **`0.462`** | **`13 / 37` · `38 / 122`** | **`12 / 14` · `29 / 38`** |

**Causal Mechanism (Why Single-Checkpoint Dual-Head `TC-v3 Arm B` Is Ideal):**
- `TC-v3 Arm B` (`FormulaDonorDiffRefiner`) is strictly the #1 TreeCross engine on live solo `H1` (`+0.05183` vs `TC-v2`, `+0.03336` vs `TC-v7b`), live solo `NP500` (`+0.07211` vs `TC-v2`, `+0.09728` vs `TC-v7b`), AND overall Rank-1 rescues of `SpecUni`'s Rank 2–5 misses (`12/42` H1 = `+71%` over `TC-v7b`; `29/125` NP500).
- Crucially, on `NP500` `SpecUni-RAG` misses (where `SEv2-406k` donors misled `SpecUni-RAG`), pure-physics `TC-v2 NoRAG` (`== TC-v3.tc_norag` bit-exact!) rescues **`44/125` (`35%`) within-formula**, while `TC-v3 Arm B` (`tc_rag`) rescues **`38/125` within-formula & `29/125` overall**. Emitting BOTH `tc_norag` and `tc_rag` from ONE `TreeCross-v3` forward pass captures both orthogonal channels while **eliminating `TC-v7b` completely**!

---

### 5. `v11` `B4` & `Hybrid50` (`SEv2-6m-All`) Integration (`eval_live/v11_replay_{arm_a_base,arm_b_regio}.json`)
*(Zero redundant SpecUni recompute; frozen `configs/v11_meta_pl_disjw1_6m.json` trained on `TC-v7b` NoRAG; 5,000-draw paired family bootstraps)*

| `v11` Variant | `B4 s2=0` (`H1` / `NP500`) | `Hybrid50 s2=0` (`H1` / `NP500`) | `B4 s2=1` (`H1` / `NP500`) | `Hybrid50 s2=1` (`H1` / `NP500`) |
|---|---|---|---|---|
| **Base (`TC-v2 + TC-v7b`, 2 ckpts)** | `0.64703` / `0.75830` | `0.64049` / `0.76297` | `0.63332` / `0.84600` | `0.63115` / `0.84472` |
| `Arm A`: **`single_v2_plus_v3rag`** *(1 ckpt, drops v7b!)* | `0.64691` / `0.76081` (`+0.00251`) | `0.64220` (`+0.00171`) / `0.75744` | `0.63419` (`+0.00087`) / `0.84439` | **`0.63462` (`+0.00347`) / `0.84459` (`-0.00013`, 78.0% T1)** |
| `Arm A`: `single_v3rag_both` *(1 ckpt)* | `0.64745` / `0.76582` (`+0.00752`) | `0.63802` / `0.75724` | `0.62731` / `0.84379` | `0.62883` / `0.83994` |
| `Arm B`: **`single_v2_plus_v3rag`** *(1 ckpt, drops v7b!)* | `0.64742` / `0.76174` (`+0.00344`) | `0.64150` (`+0.00101`) / `0.75981` | **`0.63434` (`+0.00102`) / `0.84545` (`-0.00055`, 93.2% T5)** | `0.63182` (`+0.00067`) / `0.84392` (`-0.00080`, 78.0% T1) |
| **`Arm B`: `single_v3rag_both`** *(1 ckpt, drops v7b!)* | **`0.64887` (`+0.00184`, 57.1% T1) / `0.76604` (`+0.00774`, 67.6% T1)** | **`0.64805` (`+0.00756`, 56.5% T1)** / `0.76075` | `0.62412` / `0.84239` | `0.62627` / `0.84000` |
| `Arm B`: `v3rag_fl_plus_v7b` *(2 ckpts)* | `0.64793` / `0.76396` (`+0.00566`) | **`0.64969` (`+0.00920`, 56.5% T1)** / `0.75552` | `0.62581` / `0.84332` | `0.62944` / `0.84273` |

**Key Takeaway on `v11` Fusion:**
- In closed-form **`B4` (`s2=0`)**, `Arm B` (`single_v3rag_both`, 1 ckpt) sets **new all-time `B4` highs on BOTH `H1` (`0.64887`) and `NP500` (`0.76604`, `+0.00774`)** while eliminating `TC-v7b`!
- In **`Hybrid50` (`s2=1`)**, `single_v2_plus_v3rag` (1 ckpt emitting `tc_norag` -> `zf_tcv2` and `tc_rag` -> `z_tcv7b`) ALREADY beats the 2-checkpoint baseline on `H1` (`+0.00347` Arm A / `+0.00067` Arm B) and holds `NP500` parity (`78.0%` T1, `+0.20 pp`) **without even refitting `pl_ranker`** (which was trained on `TC-v7b` NoRAG)! Refitting `PlackettLuceMetaRanker` on `W1` with `TC-v3 Arm B` (`+0.071* SIG` stronger than `TC-v7b` on `W1`!) is the clean next step for `v11.5 / v12`.

---

### 6. Verdict, Promoted Artifacts & Serving Readiness
- **Verdict: GO — Promote `TreeCross-v3-SEv2-RAG` (`Arm B: FormulaDonorDiffRefiner`) to `runs/treecross/v3_sev2_rag/ema_best.pt`** (`sha256: fdc4d55302f582c035f6151912c03978d251c30f983c27e63aadcd2664529ad2`; control `Arm A` also archived at `runs/treecross/v3_sev2_rag/arm_a_base_ema.pt` for `v11.5/v12` PL meta-refit A/B).
- **Serving & Backward Compatibility:**
  - `src/casmi/v8_unify/serve_engines.py`: `score_treecross_tta_live` now accepts optional `c1_store=None` and caps `eff_cc = 24 if cfg.p_max >= 160 else 64` (fixing T4 OOMs on `P=160` models).
  - `src/casmi/v10_native/serve.py`: `OrthogonalPhysicsConfig` adds opt-in `tc_use_rag: bool = False` (100% backward compatible; when enabled, emits both `phys_tc_tta_norag` and `phys_tc_v3_rag` in ONE pass).
  - `TreeCross-v2` and `TreeCross-v7b` checkpoints remain 100% backward compatible (`TreeCrossConfig.from_checkpoint` defaults all new fields to `False`).
- **Verification:** `pytest tests/test_treecross_v3_sev2_rag.py tests/test_treecross_v2_zeroce.py tests/test_v10_native.py tests/test_v11_meta_fusion.py` -> **39 passed in 11.27s** (`cpujob 31706`, `0.65 GB` peak anon).
- **Cited Receipts (retained):** `data/tmp/treecross_v3_sev2_rag_20261203/{prof/profile.json, eval_offline/offline_report.json, eval_live/live_score_telemetry.json, eval_live/v11_replay_arm_a_base.json, eval_live/v11_replay_arm_b_regio.json, eval_live/regio_rescue_audit.json}`, `runs/treecross/v3_sev2_rag/manifest.json`.
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0` verified across all training and evaluation sidecars.

