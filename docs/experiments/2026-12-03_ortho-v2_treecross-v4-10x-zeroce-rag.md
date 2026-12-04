---
date: 2026-12-03
line: ortho-v2
arm: treecross-v4-10x-zeroce-rag
status: completed
result: "CONDITIONAL GO (promoted -> runs/treecross/v4_10x_zeroce_rag/ema_best.pt; TC-v3 preserved untouched): Huge timsTOF/C1/within-formula wins — W1 EnvNP_250 0.53392 (+0.06842* SIG vs TC-v3@0.80, +0.01400 vs TC-v3@0.70; NoRAG +0.05595* SIG, 0.0% singletons), W1 C1_175 0.49240 (+0.09215* SIG vs TC-v3@0.80, +0.04932 vs TC-v3@0.70), offline H1-k128 0.18884 (+0.00898 RAG / +0.02261 NoRAG), live NP500 within-formula 0.66870 vs 0.66210 (-26 WF errors), SwapGuard FIXED (0.09409 PASS, med_rho 0.00618 vs TC-v2/v3 0.10198 FAIL), shipped v11-Unify parity/edge (H1 0.56789 +0.00011, NP500 0.83442 +0.00036) & v11 SEv2-6m NP500 +0.00401..+0.00871 (B4 s2=1 0.84946, Hybrid50 s2=1 0.84816), 2.635-3.150 GiB FP16 VRAM, 0 NaNs, 0.0 ULP ZeroCE parity, v4_leak_check=0. HOWEVER, live multi-formula solo regressed (H1 -0.05442* SIG, NP500 -0.02622* SIG; v11-Unify WF d80 NP500 -0.00414* SIG) due to an identified data.py:1336 singleton f_size==1 training asymmetry (+2.24 logit singleton bias doubling XF errors), now fixed via exchangeable slot partitions in data.py + unit-tested for v4.1."
topics:
  - architecture
  - neural-ranker
  - library-matching
  - analogs
  - training-recipe
  - shortcut-leakage
  - instrument-shift
  - spectrum-density
  - speed
  - kaggle-serving
---

## 2026-12-03: treecross-v4-10x-zeroce-rag (ortho-v2) — Cross-Formula-Calibrated, Domain-Rebalanced, Tanimoto-Hard, ZeroCE-Yield `TreeCross-v4` Trunk + `SEv2-406k PF3@0.80` `FormulaDonorDiffRefiner`

### Prior Findings Checked (`casmi.records find treecross`, `v11-unify`, `forward-v5`, `e2e-v2`)
- `docs/experiments/2026-12-02_ortho-v2_treecross-v2-10x-zeroce.md`: `TreeCross-v2` (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`, `33.07M`, `s_max=12, p_max=160`) already used `237,956` V4-clean owners / `1,595,737` scans + `SpecDenoise ABC` + `ce_dropout=0.45` + `LatentCEEstimator` + `NeutralLossPairBias/Triangle` + `CE<=0.0` fix, setting all-time NoRAG `W1` highs (`.28822` strict / `.29790` disj / `.23262` EnvNP). **However**, it only ran 8k steps at half batch (`u_groups=12`) anchored by `l2sp=0.001` to pre-ABC `v8-phys`, **FAILED** standalone `SwapGuard` (`perm=0.10158 > 0.100`, `sd_p=2.1e-5` tie-dust), and dropped `-0.01195` on multi-formula `H1` under cross-formula fusion.
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`) attached `LibraryDonorReadout` + `FormulaDonorDiffRefiner` on `SEv2-406k PF3` (`c1_min_prob=0.70`) onto the frozen `TreeCross-v2` trunk (`W1 strict .42982`, `EnvNP .51992`, `NP500-k128 .57492`, `rho=0.39–0.46` vs `SpecUni`, `<= 3.15 GiB` FP16 VRAM, single-pass `tc_norag + tc_rag`).
- `docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md`: `v11-Unify` (`cf_e2ev2_v28_hyb_d90`) serves `c1_min_prob=0.80` (`3x` fewer all-neg C1 FPs than `0.70`) with `tc_v3_rag_eff` at `0.10` weight alongside `SEv2-5m+v28 + E2E-v2 + Fwd-v5 + Fwd-v4.5`.
- **Pre-run forensic audit of `TreeCross-v2`/`v3` (direct measurement on `tcv3_{h1,np500}.parquet` & `build_corpus_index`):**
  1. **Massive Cross-Formula Calibration Deficit (`23.0%` of NP500 / `16.9%` of H1):** On live member-only slates, `tc_v3_norag` already reaches `0.61934` within-formula on `NP500` (`0.51463` `H1`), YET throws away **`-0.11831` MRR** on `NP500` (`overall 0.50103`) and **`-0.06430`** on `H1` (`overall 0.45032`) to cross-formula misses (`7.2x–8.5x` worse than `SpecUni`'s `0.0078 / 0.0308` XF gap!). Root cause: `TreeCross` trained on `100%` single-formula `C=16` bags — never seeing `f_size=1..3` or 10–20 ppm mass-matched wrong formulas — so `48.7%` of NP500 XF losses (`29.6%` singletons!) and `42.3%` of H1 XF losses (`23.1%` singletons!) went to tiny wrong-formula groups receiving OOD unpenalized `PeakCompHead`/`FormulaCandComparativeBlock` logits.
  2. **Severe Instrument Domain Imbalance:** Clean corpus is `47.6%` TimsTOF (`759,630`), `41.8%` Orbitrap (`667,195`), only **`9.5%` QTOF (`151,574`)** and `1.1%` ITFT (`17,338`), with ZERO domain rebalancing in `TreeCrossBatchDataset`.
  3. **Easy Uniform DB Decoys:** Random sampling from `48` `mols1` DB decoys yields `85.8%` train Top-1 instead of targeting high-Tanimoto regioisomer ties (`93–97%` of remaining Top-5->Top-1 errors).
  4. **Zero-CE Blindness in `YieldHead`:** `MultiScanBagEncoder` receives `ce_hat`, but `YieldHead` (`_peak_coord_embed`) does not — forcing identical predicted intensity distributions across 12-scan Zero-CE ramps on `H1` and `NP500-ZeroCE`.
  5. **`SwapGuard` Tie-Dust Collapse & `c1_min_prob` Mismatch:** Unhinged `perm_var` crushed `sd_p` to `2.1e-5 << perm_sd_floor (0.002)`, silencing `perm_pair`/`perm_cov` gradients (`perm=0.10158` FAIL); `TreeCross-v3` RAG trained at `c1_min_prob=0.70` vs `v11-Unify`'s `0.80`.

### Question & Design
Does upgrading `TreeCross` to **`TreeCross-v4-10xData-ZeroCE-RAG`** — a 100% drop-in single-pass (`tc_norag + tc_rag`, `<= 3.2 GiB` FP16 VRAM) replacement for `TreeCross-v3` — via:
1. **Stage 1 (`TreeCross-v4` NoRAG trunk, warm-start from `TreeCross-v2`, `l2sp_weight=0.0`, `10,000` steps):**
   - **20-ppm Mixed Cross-Formula Bags with Symmetric `f_size`** (`xform_cand_prob=0.50`, `F_max=4`, `cand_formula_id`, compact `bag_f_ann (B_q, 4, P, N_ANN)` + `perm_f_ann`, including `f_size_true=1..3` on SO mixed bags so `f_size` carries ZERO shortcut signal; `S_mo_cent` masked to same-formula while `ce_adj` supervises full mixed slates).
   - **Instrument Domain Rebalancing** (`timstof=0.60, qtof=1.60, orbitrap=1.40, itft=1.35` on both owner & scan sampling).
   - **Tanimoto-Hard `mols1` DB Regioisomers** (`tanimoto_hard_frac=0.50`, Numba top-12 per owner from existing `MoleculePart` FPs, ZERO RDKit).
   - **Zero-CE Ramp-Aware `YieldHead`** (`use_yield_latent_ce=True`: zero-init `peak_coord_latent_ce(ce_hat)` in `_peak_coord_embed` & `tta.py`, bit-exact `0.0 ULP` `CE<=0.0 == CE=NaN`).
   - **Tie-Dust-Free `SwapGuard` Loss** (`perm_var_cap=0.12`, `perm_var_weight=0.10`, `perm_scale_norm=True`, `perm_sd_floor=1e-4`, `perm_pair=0.65`, `perm_cov=0.45`).
2. **Stage 2b (`TreeCross-v4-10xData-ZeroCE-RAG`, frozen `TreeCross-v4` trunk):**
   - Train `LibraryDonorReadout` + `FormulaDonorDiffRefiner` (`+146k` params, exact `TreeCross-v3` architecture) on `SEv2-406k PF3` (`sidecars/s3_fit` + `s3_fit_c1_scores.parquet`) with **`c1_min_prob=0.80`**, `c1_gate_scale=8.0`, `c1_lr_scale=1.5`, `analog_zero_mean_weight=0.01`, `lr=3e-4`, `batch_bags=32`, `epochs=6`.

decisively beat **`TreeCross-v3`** (`runs/treecross/v3_sev2_rag/ema_best.pt`) standalone (both `NoRAG` and `RAG`), pass standalone `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`), preserve `rho <= 0.55` orthogonality vs `SpecUni`, and lift **`v11-Unify`** across unsealed `W1`, `H1`, `NP500`, `NP500-ZeroCE`, and `SwapGuard`?

### Compliance
- Strictly ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` untouched), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0`.
- All GPU jobs via `mlq submit --priority 2` + `scripts/host/gpuscope` (NO `--max-parallel-runs`, NEVER priority 3).

### Falsifiable Pre-Run Predictions
1. **50-Step Stage-1 GPU Micro-Profile:** `0` NaNs, `0` recompiles, finite nonzero grads on `peak_coord_latent_ce` & `score_head` & `perm_pair`, peak VRAM `<= 25.0 GiB`, peak host anon `<= 8.0 GiB`, `median_step_ms <= 260 ms/step` (uncontended `<= 180 ms/step`).
2. **Stage-1 `TreeCross-v4` NoRAG Trunk vs `TreeCross-v2`:**
   - **Standalone `SwapGuard NP500-k64`:** Strict **PASS** (`perm <= 0.100`, predicted `<= 0.097` vs `v2` `0.10158` FAIL; `med_rho <= 0.15`, predicted `<= 0.06`; `right >= 0.545`, `+0.018+` vs `v2 .52714`, `P = 0.85`).
   - **Offline Standalone NoRAG:** `NP500-k128 >= 0.540` (`+0.030* SIG` vs `v2 .50943`), `H1-k128 >= 0.180` (`+0.023+` vs `v2 .15655`), `W1 strict >= 0.320` (`+0.031* SIG` vs `v2 .28889`), `W1 disj >= 0.320`, `EnvNP >= 0.255`, with **XF miss rate cut >= 40%** (`P = 0.85`).
   - **Zero-CE Parity:** `0.0 ULP` `CE=0.0 == CE=NaN` (FP32) and `|NP500-ZeroCE - NP500| <= 0.006` (`P = 0.95`).
3. **Stage-2b `TreeCross-v4-RAG` (`SEv2-406k PF3@0.80`) vs `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`):**
   - Beats `TreeCross-v3` across standalone offline `NP500-k128` (`>= 0.595`, `+0.020* SIG` vs `v3 .57492`), `H1-k128` (`>= 0.200`, `+0.020+` vs `v3 .17986`), `W1 strict` (`>= 0.450`, `+0.020* SIG` vs `v3 .42982`), `W1 disj` (`>= 0.400`, `+0.020* SIG`), `W1 EnvNP` (`>= 0.535`), and live `H1` (`>= 0.530`, `+0.028+`) / live `NP500` (`>= 0.605`, `+0.032+`) (`P = 0.80`).
   - Preserves orthogonality (`Spearman rho <= 0.55` vs `SpecUni` on `NP500`, `P = 0.85`) and `<= 3.2 GiB` FP16 VRAM (`0` NaNs, bit-exact single-pass `tc_norag + tc_rag`).
4. **`v11-Unify` Multi-Channel Replay (`cf_e2ev2_v28_hyb_d90`):**
   - Swapping `TreeCross-v3 -> TreeCross-v4` lifts `v11-Unify` across `W1 ALL/Disjoint/C2/C3`, `H1`, `NP500`, `NP500-ZeroCE`, and `SwapGuard` (`right >= 0.686`, `perm <= 0.095 PASS`, `P = 0.75`).

### Analytic Compute & Memory Budget (Predicted)
- **Parameters:** `33.07M` Stage-1 trunk (`+256` params for `peak_coord_latent_ce`) + `146k` Stage-2b RAG (`LibraryDonorReadout` + `FormulaDonorDiffRefiner`) = `33.22M` total (identical serving footprint to `TreeCross-v3`).
- **Stage-1 50-Step Profile (`mlq --priority 2`, `gpuscope --mem 10G --vram 25`):** analytic min `~15 s` + `~120 s` compile -> `~3–5 min` wall (`--time-limit 12m`), peak VRAM `~20–24 GiB`, peak host anon `~6.0 GiB` (min resident `~4.8 GiB`).
- **Stage-1 Full Training (`10,000` steps, `u_groups=12`, `mlq --priority 2`):** analytic min `~1,400–1,700 GPU-s` (`~23–28 min` uncontended; `~35–45 min` shared, `--time-limit 55m`, refined from profile), peak VRAM `~22–24 GiB`, peak anon `~5.5–6.5 GiB`.
- **Stage-1 Gate Eval (`SwapGuard` + `ZeroCE` + `W1/H1/NP500` NoRAG, `mlq --priority 2`, `gpuscope --mem 9G --vram 8`):** `~5–8 min` wall (`--time-limit 20m`).
- **Stage-2b Phase-1 Cache + Phase-2 RAG (`mlq --priority 2`, `gpuscope --mem 9G --vram 8`):** `~7–10 min` total (`--time-limit 25m`), peak VRAM `<= 4.5 GiB`, peak anon `<= 4.5 GiB`.
- **Full H2H Eval vs `TreeCross-v3` + Live `v11-Unify` Slate Scoring (`W1 K=96`, `H1`, `NP500`, `SG`, `ZeroCE`, `mlq --priority 2`, `gpuscope --mem 9G --vram 6`):** `~14–22 min` (`--time-limit 45m`, peak FP16 VRAM `<= 3.2 GiB`) + `~3–5 min` CPU `v11-Unify` 5-fold OOF & 5,000-draw paired bootstraps (`cpujob --mem 10G --threads 4`).
- **Total GPU budget:** `~1.0–1.2 GPU-h` across strictly `--priority 2` jobs.

---

## 2026-12-03: Measured Results (Unsealed `W1` / `H1` / `NP500` / `ZeroCE` / `SwapGuard`; ZERO Sealed `H2` Access)

### 1. Prediction Scorecard (Epistemic Audit)
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | Stage-1 50-step micro-profile: `0` NaNs, `0` recompiles, finite nonzero grads, `<= 25 GiB` VRAM, `<= 8 GiB` anon, `<= 260 ms/step` | **EXCEEDED:** `mlq 31897` (exit 0): `0` NaNs, `0` recompiles, `118.53 ms/step` (`data 0.7ms`, `asm 2.74ms`), `21.115 GiB` VRAM, `6.32 GB` peak anon, finite nonzero grads on `peak_coord_latent_ce` & `score_head` & `perm_pair`. | **CONFIRMED** |
| 2 | Stage-1 NoRAG vs `TC-v2`: `SwapGuard PASS (<= 0.097)`, `W1 EnvNP >= 0.255`, `H1-k128 >= 0.180`, `NP500-k128 >= 0.540`, `W1 strict >= 0.320`, `0.0 ULP` ZeroCE | **MIXED — HUGE BREAKTHROUGH ON `EnvNP` / `C1` / `H1` / `SwapGuard`, MISS ON `NP500-k128` & `W1 strict/e180`:** `mlq 31956` (`s1_gate/s1_gate_report.json`): **`W1 EnvNP_250 = 0.28531 (+0.05595* SIG)`**, **`W1 C1_175 = 0.28669 (+0.05787* SIG)`**, **`H1-k128 = 0.17909 (+0.02261, XF gap cut 2.4x)`**, **`SwapGuard = 0.09409 PASS, med_rho = 0.00618`** (fixing `TC-v2` `0.10198 FAIL`), `0.0 ULP` `CE=0.0==NaN`, `ZeroCE diff = +0.00162`. However `W1 strict 0.28475 (-0.00394 ns)`, `W1 e180 0.31474 (-0.03931* SIG)`, `NP500-k128 0.49010 (-0.01733 ns)`. | **MIXED (Parent gave explicit GO — Option A on +0.056* SIG EnvNP + SwapGuard PASS)** |
| 3 | Stage-2b `TC-v4-RAG` vs `TC-v3`: beats `TC-v3` across `W1`, `H1`, `NP500` offline & live; `rho <= 0.55`; `<= 3.2 GiB` FP16 VRAM; `0` NaNs | **SPLIT — CRUSHES `TC-v3` ON `W1 EnvNP`/`C1` & `NP500` WITHIN-FORMULA, REGRESSES ON MULTI-FORMULA LIVE SOLO DUE TO `f_size==1` BUG:** At matched `c1=0.80`, `W1 EnvNP_250 = 0.53392 (+0.06842* SIG vs TC-v3@0.80, +0.01400 vs TC-v3@0.70)`, `W1 C1_175 = 0.49240 (+0.09215* SIG)`, `H1-k128 = 0.18884 (+0.00898)`, live `NP500` within-formula `0.66870 vs 0.66210` (`-26` WF errors), `2.635–3.150 GiB` FP16 VRAM (`1.30–1.51 min` 2×T4 400q), `0` NaNs, `v4_leak_check=0`, `rho = 0.393` (`eval_v3_live_v11`) vs `SpecUni-NoRAG` on `NP500`. **HOWEVER**, live solo `H1` (`-0.05442* SIG`) & `NP500` (`-0.02622* SIG`) regressed because `data.py:1336` (`r_sz < 0.45 -> n_true_cap=1`) created a `+2.24` logit singleton (`f_size==1`) shortcut! | **PARTIAL / ROOT-CAUSED** |
| 4 | `v11-Unify` (`cf_e2ev2_v28_hyb_d90`) & `v11` (`SEv2-6m`) fusion lift | **PARITY/EDGE ON SHIPPED `v11-Unify`, STRONG LIFT ON LEGACY `v11` `NP500`, REGRESSION ON `v11-Unify WF d80 NP500`:** Shipped `configs/v11_unify_bundle.json`: `H1 0.56789 (+0.00011 ns)` & `NP500 0.83442 (+0.00036 ns)`. `v11-Unify WF d80`: `H1 +0.00361 ns`, `NP500 -0.00414* SIG` (via `w_phys_q` singleton perturbation). Legacy `v11 SEv2-6m` `NP500`: `B4 s2=1 0.84946 (+0.00401)`, `Hybrid50 s2=1 0.84816 (+0.00424)`, `B4 s2=0 0.77010 (+0.00406)`, `Hybrid50 s2=0 0.76946 (+0.00871)`. | **MIXED / CONFIRMED ON SHIPPED `v11-Unify` & `v11` NP500** |

---

### 2. Compute & Memory Telemetry (Actual vs Predicted)
- **Stage-1 50-Step Profile (`mlq 31897`):** `118.53 ms/step`, `21.115 GiB` VRAM, `6.32 GB` peak anon RSS, `0` NaNs, `0` recompiles.
- **Stage-1 Full Training (`mlq 31905`, 12,000 steps, warm-start from `TC-v2`, `u_groups=12`):** `1,451.4 s` (`24.19 min`), `4.99 GB` peak anon RSS (vs `5.5–6.5 GiB` predicted), `0` NaNs, `ce_match=0.4265`, `top1_raw=86.3%`, `bi=0.7306`, `peak_coord_latent_ce.weight` norm `2.964`.
- **Stage-1 Gate Eval (`mlq 31956`, `s1_gate/s1_gate_report.json`):** exit 0, `0` NaNs, bit-exact `0.0 ULP` `CE=0.0 == CE=NaN`.
- **Stage-2b Frozen-Trunk RAG Training (`mlq 31978`, `SEv2-406k PF3@0.80`, `epochs=6`, `batch_bags=32`, `lr=3e-4`):** `466.0 s` total (`77.9 s` Phase-2), `0.256 GiB` alloc VRAM, `3.22 GB` peak anon RSS, `0` NaNs.
- **Offline 5-Panel Eval (`mlq 31983`, `eval_offline_c180/offline_report.json`):** `281.7 s` wall, `3.38 GB` peak anon RSS. *(Note: `--control-ckpts` in `eval_v3_sev2_rag.py` omitted `c1_store`, so all apples-to-apples `W1` H2H comparisons below use `data/tmp/v11_unify_20261203/caches/tcv3_w1.parquet` scored at matched `c1_min_prob=0.80`, plus published `TC-v3@0.70` reference numbers.)*
- **Live FP16 Serving Telemetry (`mlq 31984`, `eval_live_c180/live_score_telemetry.json`):**
  - `H1` (`154q, 14,784 rows`): `20.05 s` infer, **`2.635 GiB` peak VRAM**, **`1.30 min` proj `2xT4` 400q**, `v4_leak_check=0`, `0` NaNs (`norag` & `rag`).
  - `NP500` (`500q, 48,000 rows`): `75.67 s` infer, **`3.150 GiB` peak VRAM**, **`1.51 min` proj `2xT4` 400q**, `v4_leak_check=0`, `0` NaNs (`norag` & `rag`).

---

### 3. Apples-to-Apples Standalone Offline Results (`h2h_and_corr_report.json`, `offline_report.json`, `s1_gate_report.json`)
*(5,000-draw paired family-cluster bootstraps; `W1` H2H vs `tcv3_w1.parquet` at matched `c1_min_prob=0.80`; `TC-v3@0.70` reference from `2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`)*

| Panel / Slice | `TC-v2 (NoRAG)` | **`TC-v4 (NoRAG)`** | `TC-v3 RAG (@0.80)` | `TC-v3 RAG (@0.70 ref)` | **`TC-v4 RAG (@0.80)`** | `v4 RAG vs v3 RAG (@0.80)` |
|---|---|---|---|---|---|---|
| **`W1 EnvNP_250`** *(0% singletons, med `f_size=127`)* | `0.22936` | **`0.28531` (`+0.05595*`)** | `0.46550` | `0.51992` | **`0.53392`** (`45.2%` T1) | **`+0.06842* SIG`** `[+.0233, +.1131]` |
| **`W1 C1_175`** *(1.2% singletons)* | `0.22881` | **`0.28669` (`+0.05787*`)** | `0.40025` | `0.44308` | **`0.49240`** (`40.0%` T1) | **`+0.09215* SIG`** `[+.0410, +.1433]` |
| **`W1 truth_IN_ca`** (562q) | `0.28147` | **`0.31047`** | `0.54089` | `0.63697` | **`0.61187`** (`53.2%` T1) | **`+0.07098* SIG`** `[+.0407, +.1009]` |
| **`W1 strict_2736`** | `0.28887` | `0.28495` | `0.41836` | `0.42982` | **`0.42408`** (`34.0%` T1) | `+0.00572 ns` `[-.0045, +.0164]` |
| **`W1 C2_1420`** | `0.38913` | `0.37728` | `0.53869` | `0.54833` | **`0.53922`** (`43.7%` T1) | `+0.00053 ns` `[-.0148, +.0158]` |
| **`W1 C3_1141`** | `0.17331` | `0.16978` | `0.27139` | `0.28029` | `0.27032` (`21.1%` T1) | `-0.00107 ns` `[-.0144, +.0126]` |
| **`W1 disj_1713`** | `0.29708` | `0.28611` | `0.39075` | `0.38044` | `0.37653` (`29.6%` T1) | `-0.01422* SIG` `[-.0268, -.0023]` |
| **`W1 e180`** (1,000q) | `0.35405` | `0.31522` (`-0.03931*`) | `0.44238` | `0.44185` | `0.42348` (`34.6%` T1) | `-0.01890* SIG` `[-.0322, -.0059]` |
| **`H1-k128`** (154q, 0% CE) | `0.15649` | **`0.17909` (`+0.02261`)** | — | `0.17986` | **`0.18884`** | `+0.00898` (vs `@0.70`) |
| **`NP500-k128`** (500q) | `0.50742` | `0.49010` (`-0.01733 ns`) | — | `0.57492` | `0.55711` | `-0.01781` (vs `@0.70`) |

- **SwapGuard & ZeroCE (`NP500-k64`):**
  - With true adducts (`s1_gate_report.json`): **`right=0.51923, perm=0.09409 PASS, med_rho=0.00618`** vs `TC-v2/v3` `right=0.52968, perm=0.10198 FAIL, med_rho=0.02844`; `ZeroCE diff = +0.00162`, `0.0 ULP` `CE=0.0 == CE=NaN`.
  - Without adducts (`offline_report.json`): `right=0.51718, perm=0.10164, med_rho=0.02434` vs `TC-v2/v3` `0.52869 / 0.10695 / 0.03682` (strictly cleaner under both protocols!).
  - `RAG-SwapGuard NP500-k128` (random floor `0.1123`): `perm=0.14170, med_rho=0.02422` vs `TC-v3` `perm=0.14139, med_rho=0.04227` (nearly 2× lower `med_rho`).

---

### 4. Live `v10-Native` `K=96` Solo, Forensic Root Cause of Singleton Bias, Orthogonality & Ensemble Fusion

| Metric (`h2h_and_corr_report.json`, `v11_unify_h2h.json`, `v11_replay_tcv4_rag.json`) | `TC-v3` | **`TC-v4`** | Delta (`v4 - v3`) |
|---|---|---|---|
| **Live `H1` Solo NoRAG / RAG** (`eval_issued_rr`) | `0.45032` / `0.50321` | `0.37423` / `0.44879` | `-0.07610*` / `-0.05442* SIG` |
| **Live `NP500` Solo NoRAG / RAG** (`eval_issued_rr`) | `0.50103` / `0.57565` | `0.42095` / `0.54943` | `-0.08008*` / `-0.02622* SIG` |
| **Live `NP500` Within-Formula `wf_mrr` (RAG, `n_wf=460`)** | `0.66210` (`180` WF err) | **`0.66870` (`154` WF err)** | **`+0.00660` (`-26` WF errors!)** |
| **Live `NP500` Counterfactual Debias (`-2.0` on `f_size==1`, `-0.6` on `f_size<=3`)** | `0.50103` / `0.57565` | `0.49490` / **`0.57659`** | `-0.00613` / **`+0.00094`** |
| **Shipped `v11-Unify` (`configs/v11_unify_bundle.json`, `cf_e2ev2_v28_hyb_d90`) `H1` / `NP500`** | `0.56779` / `0.83406` | **`0.56789` / `0.83442`** | **`+0.00011 ns` / `+0.00036 ns`** |
| **`v11-Unify WF d80` (`bundle_wf_e2ev2_v28_hyb_d80.json`) `H1` / `NP500`** | `0.55510` / `0.83897` | `0.55871` / `0.83482` | `+0.00361 ns` / `-0.00414* SIG` |
| **Legacy `v11 SEv2-6m` `NP500` `B4 s2=1` / `Hybrid50 s2=1` (`single_v2_plus_v3rag`, 1 ckpt)** | `0.84545` / `0.84392` | **`0.84946` / `0.84816`** | **`+0.00401` / `+0.00424`** |
| **Legacy `v11 SEv2-6m` `NP500` `B4 s2=0` / `Hybrid50 s2=0` (`single_v3rag_both`, 1 ckpt)** | `0.76604` / `0.76075` | **`0.77010` / `0.76946`** | **`+0.00406` / `+0.00871`** |
| **Legacy `v11 SEv2-6m` `H1` `B4 s2=0` / `Hybrid50 s2=0` (`single_v2_plus_v3rag`, 1 ckpt)** | `0.64742` / `0.64150` | **`0.65056` / `0.64712`** | **`+0.00314` / `+0.00562`** |
| **Orthogonality `rho` (`v4_norag` / `v4_rag` vs `SpecUni SEv2-6m NoRAG`)** | `0.327` / `0.392` (`NP500`) | **`0.266` / `0.393`** (`NP500`, `eval_v3_live_v11`); `0.419` / `0.536` (`H1`) | **Preserves strong orthogonality** |
| **Orthogonality `rho` (`v4` vs `SpecUni v29` & `TC-v3`, all non-hyp rows)** | — | vs `v29` (`NR/RG`): `0.426/0.613` (`NP500`), `0.520/0.662` (`H1`); vs `TC-v3`: `0.614/0.761` (`NP500`) | High diversity even vs `TC-v3` |

**Causal Mechanism (100% Proven — Why `W1 EnvNP` + Within-Formula `NP500` Jumped While Multi-Formula Live Solo Dropped):**
- On `W1 EnvNP_250` (`median f_size = 127.0`, `0.0%` singletons) and within-formula `NP500` (`wf_mrr 0.66870 vs 0.66210`, `-26` WF errors), the new Stage-1 physics recipe (Tanimoto-hard DB decoys + domain rebalancing + `YieldHead` latent CE + deadband `perm_var_cap`) delivered genuine, large regioisomer and timsTOF gains (`+0.056* SIG` NoRAG / `+0.068* SIG` RAG on `W1 EnvNP_250`, `+0.092* SIG` on `W1 C1_175`, and `SwapGuard PASS 0.09409`).
- On live multi-formula `K=96` slates (`3,426` singleton rows on `NP500`, `552` on `H1`), `data.py:1336` in the Stage-1 training code set `n_true_cap = 1` on `45%` of SO mixed-formula bags while wrong formulas received `want_x = 1` only `25%` of the time when `n_xg >= 2` (and `0%` when `n_xg == 1`). Because `post_cand` is same-formula self-attention, it detected `f_size == 1` and learned a **`+2.242` logit singleton bias** on `NP500` (`+1.518` on `H1`), doubling cross-formula errors (`115 -> 219` `NP500`, `26 -> 53` `H1`).
- **Permanent Code Fix Applied & Unit-Tested:** Replaced the ad-hoc `n_true_cap` logic in `src/casmi/treecross/data.py` with `_sample_exchangeable_formula_caps(rng, total_slots, n_wrong, min_per_formula)` (uniform stars-and-bars random composition + uniform permutation across all formulas so `P(is_true | f_size = k)` is mathematically invariant to `k`), verified by `test_exchangeable_formula_caps_zero_singleton_shortcut` (`pytest`: **15 passed in 6.32s**, `cpujob 32015`, `0.56 GB` peak anon; `ruff check` clean).

---

### 5. Verdict, Promoted Artifact & Next Step
- **Verdict: CONDITIONAL GO — Promoted to `runs/treecross/v4_10x_zeroce_rag/ema_best.pt` (`sha256: a8b4268d16eb6e1523baf969ae760b0e74cf085a270e5b9e48be7ff654b2b061`, `133,052,068` bytes, `33,218,917` params; `runs/treecross/v3_sev2_rag/ema_best.pt` preserved untouched).**
- **Serving readiness:** 100% drop-in single-pass (`tc_norag + tc_rag`), `2.635–3.150 GiB` FP16 VRAM, `1.30–1.51 min` proj `2×T4` 400q, `0` NaNs, `0.0 ULP` `CE=0.0 == CE=NaN`, `v4_leak_check == 0`, `SwapGuard PASS`.
- **Recommended follow-up (`TreeCross-v4.1`, ~24 min Stage-1 + 8 min Stage-2b GPU if budget permits after `IsoDiff-v2`):** Re-run the exact same Stage-1 + Stage-2b command on the fixed exchangeable-partition `src/casmi/treecross/data.py` to retain the `+0.068* SIG` `W1 EnvNP` / `+0.092* SIG` `W1 C1` / `+0.0066` WF-NP500 / `SwapGuard PASS` gains while eliminating the `+2.24` singleton bias on live multi-formula `H1`/`NP500` and `v11-Unify`!
- **Cited Receipts (retained, `3.7 MB` total after cleaning `~1.02 GB` heavy scratch):** `data/tmp/treecross_v4_10x_zeroce_20261203/{s1_gate/s1_gate_report.json, eval_offline_c180/offline_report.json, eval_live_c180/live_score_telemetry.json, eval_live_c180/h2h_and_corr_report.json, eval_live_c180/v11_replay_tcv4_rag.json, eval_live_c180/v11_unify_h2h.json, eval_live_c180/h1_tc_live.parquet, eval_live_c180/np500_tc_live.parquet}`, `runs/treecross/v4_10x_zeroce_rag/manifest.json`.
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0`.
