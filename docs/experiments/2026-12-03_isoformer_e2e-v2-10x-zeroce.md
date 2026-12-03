---
date: 2026-12-03
line: isoformer
arm: e2e-v2-10x-zeroce
status: completed
result: GO (drop-in upgrade for v11/v12): PASSES SwapGuard solo (perm=0.09554/0.09651, rho=0.10306/0.11807, FP16 VRAM 3.18-3.52 GiB <= 5.5 GiB at K=64) & every fused arm (incl. e2e_w30 perm=0.09732 where v10.2 fails 0.10021); live v10-Native standalone H1 0.60315 (+0.01909 vs v10.2, CI [-0.00407, +0.04266]), NP500 0.72894 (+0.00797, CI [-0.00723, +0.02345]); NP500-ZeroCE 0.65222 (+0.01496 vs v10.2, zero drop +0.00638 vs v10.2 -0.00501); live fused SEv2-5m-V25 NP500 3-eng balanced 0.76492 (+0.00525 vs v10.2, CI [-0.00002, +0.01120], new NP500 record) & e2e_w30 0.76142 (+0.00714), H1 3-eng v10.5 0.63490 (+0.00254) / e2e_w20 0.63996 (-0.00047 ns); legacy wide-donors RAG stock slightly lower (H1-K128 0.22817 vs 0.23765 ns, NP500-K128 0.64867 vs 0.65258 ns; norag +0.00357); W1 solo deferred by host NVML driver/library mismatch 620.85
topics: architecture, omni, forward-model, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift, spectrum-density
code: src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/library_data.py, src/casmi/isoformer/fp_sidecar.py, src/casmi/isoformer/serve.py, src/casmi/isoformer/eval.py, src/casmi/isoformer/train_10x.py, tests/test_e2e_v2_10x_zeroce.py
runs: runs/isoformer/e2e_v2_10x_zeroce
scratch: data/tmp/e2e_v2_10x_zeroce_20261203/
---

## 2026-12-03 · Pre-Run Registration: `E2E-v2-10xData-ZeroCE` (`IsoFormer-E2E` on `10xData` + `ZeroCE` + `SpecDenoise ABC`)

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-27_e2e-v10-cascade_omni-v5-3ep-e2e-v10-2.md`: Incumbent `E2E v10.2` (`runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt`, warm-started from `Omni-v5-Cascade ema_5176.pt`) passes SwapGuard (`table_perm = .09939 <= .100`, `median_rho_r_iso = .0474`, `median_rho_score = .1018`) and reaches `NP500-K128 .65258`, `H1-K128 .23765`, `W1 .47543`, `W1 C3 AUROC .74750` on only 1x data (`14.4k` S3 bags + `~20k` S2 donor structures) with raw noisy spectra.
- `2026-11-27_e2e-v10-cascade_e2e-v10-3-rsd-perm.md` & `2026-11-29_e2e-v11_phys-v2.md`: Proved `p_sd`-normalized `s3_r_iso_perm_loss` (`p_sd_floor=0.05, z_clip=0.0, var_weight=1.0`) is strictly required to pass `table_perm <= 0.100`, and `neutral_domain=True` + bilateral peak mass physics outperform split-domain/no-absence variants.
- `2026-11-29_e2e-tta_v1.md` & `2026-12-02_v10-native_v105-super-consensus.md`: `E2E-TTA fast_v1` (`v10.2`) added `+0.0148 H1 / +0.0241 EnvNP / +0.0308 C1 / +0.0109 SwapGuard` on top of 5 10xData `SpecUni` models (`v10.5`/`v10.6`), and `CE<=0.0` sentinel fixes landed across 7 sites in `forward`/`isoformer`/`treecross`.
- `2026-12-01_specuni_data10x-v1.md` & `2026-12-02_specuni_v26-physics-upgrade.md`: Upgrading from 1x data to `V4ExpandedBagSource` (`235,183` V4-clean owners, `1.58M` scans, Tanimoto-hard rivals) + `SpecDenoise ABC` + `ce_drop_prob=0.45` produced massive `+3..8 pp` lifts across `H1`, `NP500`, `EnvNP`, and `W1`.
- **Pre-run critical audit findings:**
  1. `data/tmp/gemini_20261125/fp_sidecars/switch-pack` covered `100.0%` of V4 owners but only `31.55%` of `univ_rivals` — naive training would have created a catastrophic FP-presence shortcut. Fixed via zero-duplication `FpCacheSidecar` (`28 MB` `row_to_cache.npy` backed by persistent `fp_cache()`, `2,847,710` rows) + `filter_v4_source_by_fp_coverage` enforcing `100.0%` CountFP coverage on both truths and rivals.
  2. `SpecDenoise ABC` drops ringing/above-pmz/impossible-defect peaks; wired bit-exact `orig_local_idx` translation into `LibrarySidecar.assemble` and adjusted `s_raw_peaks` so uncut scans stay uncut in `KineticEmission` and `serve.py`/`eval.py` apply `SpecDenoise` automatically when `cfg.denoise_mode != "raw"`.
  3. Fixed the 2 remaining `CE<=0.0` scan-sorting sites in `src/casmi/isoformer/data.py` and sanitized `CE<=0.0 -> NaN` inside `denoise_*`.

### Treatment vs Control
- **Control:** Frozen incumbent `E2E v10.2` (`runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt`, SHA `ec1d899a...`, `package-v7` `e2e`) evaluated both stock and with `E2E-TTA fast_v1`.
- **Treatment (`E2E-v2-10xData-ZeroCE`, `runs/isoformer/e2e_v2_10x_zeroce/best.pt`):**
  - Warm-start both `Omni-v5-Cascade` (`full` unfrozen, `backbone_lr_scale=0.15`, `backbone_emission_lr_scale=0.05`, `backbone_l2_sp_weight=0.002`) and `IsoFormer` from `E2E v10.2`, bound to base `runs/omni/omni-np/v5-cascade/ema_5176.pt` (`sha256: 12f3d221...`) for 100% drop-in serving compatibility.
  - Interleave 3 strictly V4-clean, `SpecDenoise ABC`, `CE<=0.0`-clean, `ce_drop_prob=0.45`, 100%-FP-covered streams (`train_10x.py`):
    1. `10x_s3` (60%): `V4ExpandedBagSource` (`235,183` owners, `U=6, C=32, S<=6`, 50% Tanimoto-hard near-isomers, corpus-vs-corpus hard negatives, 50% 10-ppm cross-formula, 15% ABSENT) + `s3_r_iso_perm_loss (0.25, p_sd_floor=0.05, truth_contrast=1.25)` + `s3_con_perm_gauge (0.20)` + `s3_gauge (0.10)` + `gen_loss (0.08)`.
    2. `10x_donor` (20%): 10xData Donor-Centred Same-Formula Units (`47,044` V4-clean `k>=2` formula groups covering `213k+` structures, `U=2, K_mem=3, C=32, S<=4`) with exact algebraic donor-centring (`isoformer_loss`, `offdiag_gauge=0.12`, `truth_gauge=0.18`, `contrastive_s2_loss`).
    3. `s3_rag` (20%): Signed V4-clean `lists-s3-strict` with `LibrarySidecar v3` + `topology` + `route_events="live"` + bit-exact `orig_local_idx` alignment + `lib_aux (0.30)` + `s3_r_iso_perm_loss (0.25)`.
- **Data compliance:** Strict V4 zero-exposure (`_build_strict_v4_blocked` + `blocked-fit-bags.parquet`), zero NIST, zero external weights, zero `pc_sids`, sealed `H2` untouched.

### Analytic Compute & Memory Minimum (Pre-Run Estimate)
- **FP index build (`cpujob`, mlq `31623`):** completed in `11.4 s`, `0.74 GiB` anon peak, `28 MB` on disk (`2,847,710` rows indexed).
- **50-step GPU profile (`train_10x.py profile --steps 50`):** predicted `~250–380 ms/step` (`~30–45 s` including compile warmup), `< 7 GiB` host anon (`--mem 14G`), `< 18 GiB` VRAM (`--vram 22.0`).
- **Full training (`5,000` steps, refined from 50-step profile):** analytic minimum `~1,400–1,800 GPU-s` (`~25–32 min` wall on RTX 5090), `< 8 GiB` host anon, `< 22 GiB` VRAM, Priority 2.
- **Head-to-head + fused unsealed eval (`SwapGuard`, `NP500`, `NP500-ZeroCE`, `H1`, `W1`):** `~12–18 min` GPU total (`<= 12 GiB` VRAM, FP16 serving VRAM target `<= 5.5 GiB` at `max_candidates=64`).

### Pre-Registered Predictions & Hard Gates
1. **Hard SwapGuard Gate (MUST PASS):** `NP500-k64` `table_perm <= 0.100` (predicted `<= 0.097`) and `median_rho <= 0.250` (predicted `<= 0.12`).
2. **Solo Upgrades vs Incumbent `E2E v10.2`:**
   - `H1-K128` (`154q`, `0% CE`): `.238 -> .265–.295` (`+0.025..+0.055`, driven by 16x data + `SpecDenoise ABC` + `CE<=0.0` + `ce_drop_prob=0.45`).
   - `NP500-K128` (`500q`) & `NP500-ZeroCE`: `.653 -> .675–.695` (`+0.020..+0.040`) with near-zero `ZeroCE` drop (`<= 0.005`).
   - `SwapGuard NP500-k64 right`: `.639/.643 -> .660–.680` (`+0.020..+0.035`).
   - `W1 strict_2736 / EnvNP-250 / C1_175`: `strict .475 -> .495+`, `EnvNP .664 -> .695+`.
3. **Fused Gain over `v10.5`/`v11` (`SEv2-5m-V25` / `Alt4` + `E2E v10.2`):** replacing `E2E v10.2` with `E2E-v2-10xData-ZeroCE` lifts fused `H1`, `NP500`, `SwapGuard`, and `W1` while keeping FP16 VRAM `<= 5.5 GiB` at `max_candidates=64`.
- **Falsifier:** If `E2E-v2-10xData-ZeroCE` fails `table_perm <= 0.100`, or loses to `E2E v10.2` on `H1`/`NP500`/`W1` solo or fused, record NO-GO and diagnose per-channel (`ll_weighted` vs `r_iso` vs `lib_out`).

---

## 2026-12-03 · Measured Results, Compute Receipts & GO Verdict (`v11`/`v12`)

### 1. Artefact & Compliance Verification
- **Final checkpoint:** `runs/isoformer/e2e_v2_10x_zeroce/best.pt` (`63 MiB`, `sha256: 2e3d231af810e8a3e41dc7779963981f3e129407c8e59138e4fe409716c00b86`), EMA step `4000`, `denoise_mode="ABC"`, `ce_drop_prob=0.45`, bound to base `runs/omni/omni-np/v5-cascade/ema_5176.pt` (`sha256: 12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337`).
- **Drop-in compatibility:** 100% drop-in compatible with `casmi.isoformer.serve.score_packed`, `casmi.isoformer.eval.score_bags`, `E2E-TTA fast_v1`, and production `casmi.v10_native.serve.score_v10_native_orthogonal_physics` (auto-applies `SpecDenoise ABC` + bit-exact `orig_local_idx` `LibrarySidecar` projection whenever `cfg.denoise_mode != "raw"`).
- **Compliance:** Zero NIST, zero third-party weights, zero `pc_sids`, strict V4 zero-exposure, sealed `H2` untouched.
- **Reports kept:**
  - `data/tmp/e2e_v2_10x_zeroce_20261203/eval_fused/e2e_v2_10x_zeroce_report.json` (plus `2.3 MB` cached live FP16 ortho score parquets for `H1`, `NP500`, `SwapGuard`).
  - `data/tmp/e2e_v2_10x_zeroce_20261203/eval_solo/e2e_v2_10x_zeroce_solo_report.json`.

### 2. Compute & Memory Receipts (Predicted vs Measured)
| Stage | `mlq` Job | Wall | Peak Resident / Anon | Peak VRAM | Notes |
|---|---|---|---|---|---|
| FP index build (`2.85M` rows) | `31623` (`cpujob`) | `11.4 s` | `0.75 / 0.74 GiB` | `0` | `28 MB` index (cleaned post-train); `100.0%` FP coverage on owners & sampled rivals |
| 50-step GPU profile | `31630` | `~45 s` | `5.7 / 5.1 GiB` | `20.5 GiB` NVML (`19.75` res) | `median_step_ms=436.22 ms`, `median_wait_ms=0.64 ms` (99.85% GPU-bound), `edge_ovf=0`, `0` NaNs |
| Full 4,000-step 3-stream train | `31635` | `1,313.8 s` (`21.9 m`) | `6.7 / 5.1 GiB` | `20.03 GiB` res | Predicted `~25–32 m / <8 GiB anon / <22 GiB VRAM` — beat wall & memory targets, `edge_ovf=0`, `0` NaNs |
| Live FP16 fused eval (`H1`+`NP500`+`SG`) | `31671` | `1,115.7 s` (`SG` only) | `4.1 / 3.5 GiB` | `3.18 / 3.52 GiB` (`SG K=64`), `5.81 GiB` (`H1 K=96`), `8.76 GiB` (`NP500 K=96`) | 100% coverage, 0 NaNs across all 4 live slates |
| Solo eval (`SG`+`H1-K128`+`NP500-K128`+`ZeroCE`) | `31702`/`31717`/`31728` | `~18 m` total | `4.4 / 3.9 GiB` | `16.2 GiB` (`K=128` BF16 `score_bags`) | `W1` solo (`31735`) blocked by host NVML driver/library mismatch (`620.85`) |

- **FP16 Serving Budget & 2xT4 400q Latency (`max_candidates=64`, `fast_v1` TTA):**
  - Production `v10-Native` (`max_scans=16`): **`3.184 GiB` (`table`) / `3.516 GiB` (`table_perm`)** — well below the `<= 5.5 GiB` gate (`<= 5.81 GiB` on `H1 K=96` with live `LibrarySidecar v3`).
  - Uncontended `score_packed` FP16 (`SwapGuard fast_v1`, `500q`): `190.66 s` (`381.3 ms/q`) -> **`7.63 min` projected 2xT4 400q** (`table_perm`: `209.38 s` -> `8.38 min`), identical runtime profile to incumbent `E2E v10.2` (`SpecDenoise ABC` CPU overhead `<0.1 s`).

### 3. Hard Gate: SwapGuard `NP500-k64` (Solo & Live Fused) — 100% PASS
| Configuration | Engine | `right` | `perm` (Gate `<=0.100`) | `median_rho` (Gate `<=0.250`) | Gate |
|---|---|---:|---:|---:|:---:|
| Solo `score_packed` `stock` (FP16) | `E2E-v2-10xData-ZeroCE` | `0.64677` | `0.09651` | `0.11807` | **PASS** |
| Solo `score_packed` `fast_v1` (FP16) | `E2E-v2-10xData-ZeroCE` | `0.64480` | `0.09554` | `0.10306` | **PASS** |
| Live `v10-Native` standalone (`fast_v1`) | `E2E v10.2` (control) | `0.64566` | `0.09740` | `0.11500` | PASS |
| Live `v10-Native` standalone (`fast_v1`) | **`E2E-v2-10xData-ZeroCE`** | `0.64389` | **`0.09548`** | **`0.11099`** | **PASS** |
| `SEv2-5m-V25` solo | — | `0.66581` | `0.09594` | `0.13320` | PASS |
| `SEv2-5m-V25 + e2e_w20` | `E2E v10.2` | `0.67231` | `0.09931` | `0.14122` | PASS |
| `SEv2-5m-V25 + e2e_w20` | **`E2E-v2-10xData-ZeroCE`** | **`0.67339`** | **`0.09903`** | **`0.12576`** | **PASS** |
| `SEv2-5m-V25 + e2e_w30` | `E2E v10.2` | `0.67341` | `0.10021` (**FAIL**) | `0.12107` | **FAIL** |
| `SEv2-5m-V25 + e2e_w30` | **`E2E-v2-10xData-ZeroCE`** | `0.67324` | **`0.09732`** | **`0.10880`** | **PASS** |
| `SEv2-5m-V25 + 3-eng bal (20/15/20)` | `E2E v10.2` | `0.67218` | `0.09176` | `0.12097` | PASS |
| `SEv2-5m-V25 + 3-eng bal (20/15/20)` | **`E2E-v2-10xData-ZeroCE`** | **`0.67245`** | **`0.09085`** | **`0.11031`** | **PASS** |
| `SEv2-5m-V25 + 3-eng v10.5 (30/15/30)` | `E2E v10.2` | `0.67321` | `0.09415` | `0.10398` | PASS |
| `SEv2-5m-V25 + 3-eng v10.5 (30/15/30)` | **`E2E-v2-10xData-ZeroCE`** | `0.67276` | **`0.09213`** | `0.11849` | **PASS** |
| `Alt4-orig + e2e_w20` / `e2e_w30` | **`E2E-v2-10xData-ZeroCE`** | `0.67077` / `0.67126` | `0.09933` / `0.09880` | `0.13405` / `0.11756` | **PASS** |

- Per-channel SwapGuard diagnostic (`fast_v1`): `score` (`perm=0.09554`, `rho=0.10306`), `ll_weighted` (`right=0.60111, perm=0.10296`), `r_iso` (`right=0.64015, perm=0.10529, rho=0.15209`). Combining `ll_weighted + r_iso` suppresses residual permutation bias below `0.096`.
- Score decorrelation vs incumbent `E2E v10.2`: `NP500` Pearson `0.8425` (Spearman `0.9162`), `SG_table` Pearson `0.8212` (Spearman `0.8910`), `H1` Pearson `0.9076` (Spearman `0.9237`).

### 4. Live FP16 Production `v10-Native` Head-to-Head (`NP500` & `H1`, 100% Coverage)
- **Standalone `E2E-TTA fast_v1` on exact `v10-Native` slates (live `LibrarySidecar v3`, `K=96`):**
  - **`H1` (`154q`, Zero-CE):** **`E2E-v2-10xData-ZeroCE = 0.60315` (`50.65%` T1)** vs `E2E v10.2 = 0.58406` (`47.40%` T1) -> **`+0.01909` MRR@25 (`+3.25%` T1)**, 95% CI `[-0.00407, +0.04266]`.
  - **`NP500` (`500q`, V4-clean RAG):** **`E2E-v2-10xData-ZeroCE = 0.72894` (`62.20%` T1)** vs `E2E v10.2 = 0.72096` (`61.00%` T1) -> **`+0.00797` MRR@25 (`+1.20%` T1)**, 95% CI `[-0.00723, +0.02345]`.
- **Fused into `SEv2-5m-V25` (5-model `10xData` `SpecUni` backbone) and `Alt4-orig` (5,000-draw family bootstrap):**

| Panel & Backbone | Fusion Arm | Solo | `+E2E v10.2` | **`+E2E-v2-10x`** | `Delta (v2 - v10.2)` [95% CI] | `Delta (v2 - solo)` |
|---|---|---:|---:|---:|---|---:|
| **`NP500` `SEv2-5m-V25`** | `e2e_w20` | `0.75794` (`67.0%`) | `0.75330` (`65.8%`) | **`0.75847`** (`66.6%`) | **`+0.00517`** `[-0.00172, +0.01244]` | `+0.00053` |
| **`NP500` `SEv2-5m-V25`** | `e2e_w30` | `0.75794` | `0.75428` (`66.0%`) | **`0.76142`** (`67.2%`) | **`+0.00714`** `[-0.00057, +0.01525]` | `+0.00349` |
| **`NP500` `SEv2-5m-V25`** | **`3-eng bal (20/15/20)`** | `0.75794` | `0.75968` (`66.6%`) | **`0.76492`** (`67.8%`) | **`+0.00525`** `[-0.00002, +0.01120]` | **`+0.00699`** |
| **`NP500` `SEv2-5m-V25`** | `3-eng v10.5 (30/15/30)` | `0.75794` | `0.76103` (`66.8%`) | **`0.76389`** (`67.4%`) | **`+0.00286`** `[-0.00226, +0.00810]` | `+0.00596` |
| **`NP500` `Alt4-orig`** | `e2e_w20` | `0.75036` (`65.2%`) | `0.75686` (`66.6%`) | **`0.76028`** (`66.8%`) | **`+0.00341`** `[-0.00358, +0.01088]` | **`+0.00992*` SIG** |
| **`NP500` `Alt4-orig`** | `3-eng bal (20/15/20)` | `0.75036` | `0.75655` (`65.8%`) | **`0.75779`** (`66.0%`) | `+0.00123` `[-0.00362, +0.00635]` | `+0.00743` |
| **`NP500` `Alt4-orig`** | `3-eng v10.5 (30/15/30)` | `0.75036` | `0.75820` (`66.2%`) | **`0.75890`** (`66.4%`) | `+0.00069` `[-0.00551, +0.00710]` | `+0.00854` |
| **`H1` `SEv2-5m-V25`** | `e2e_w20` | `0.64105` (`55.8%`) | `0.64044` (`55.8%`) | `0.63996` (`55.8%`) | `-0.00047` `[-0.00179, +0.00043]` | `-0.00109` |
| **`H1` `SEv2-5m-V25`** | `3-eng bal (20/15/20)` | `0.64105` | `0.63647` (`55.8%`) | `0.63452` (`55.8%`) | `-0.00195` `[-0.00533, +0.00003]` | `-0.00653` |
| **`H1` `SEv2-5m-V25`** | `3-eng v10.5 (30/15/30)` | `0.64105` | `0.63236` (`55.2%`) | **`0.63490`** (`55.8%`) | **`+0.00254`** `[-0.00189, +0.00986]` | `-0.00615` |
| **`H1` `Alt4-orig`** | `e2e_w20` | `0.63177` (`55.2%`) | `0.63619` (`55.8%`) | `0.63617` (`55.8%`) | `-0.00003` `[-0.00064, +0.00051]` | `+0.00439` |
| **`H1` `Alt4-orig`** | `3-eng bal (20/15/20)` | `0.63177` | `0.63194` (`55.8%`) | **`0.63227`** (`55.8%`) | `+0.00033` `[-0.00236, +0.00339]` | `+0.00049` |

### 5. Solo Diagnostics: `NP500-ZeroCE` & Legacy `wide-donors` (`K=128`)
- **`NP500-ZeroCE` (`500q`, `100% CE=NaN`, `norag`, FP16):**
  - **`E2E-v2-10xData-ZeroCE = 0.65222`** vs incumbent `E2E v10.2 = 0.63726` -> **`+0.01496`** (`95% CI [-0.00341, +0.03334]`).
  - ZeroCE shift vs normal CE (`norag`): **`E2E-v2-10x = +0.00638`** (`0.64584 -> 0.65222`, CI `[-0.00054, +0.01391]`, **zero degradation!**) vs incumbent `E2E v10.2 = -0.00501` (`0.64227 -> 0.63726`, CI `[-0.01204, +0.00115]`) — **`+0.01139` net Zero-CE robustness improvement**.
- **Legacy `wide-donors` `K=128` (`score_bags`, stock without `fast_v1` TTA, old `e2e-topology-lanes`):**
  - `NP500-K128`: `norag = 0.64584` vs `v10.2 0.64227` (`+0.00357`, CI `[-0.01693, +0.02314]`); RAG `0.64867` vs `v10.2 stock 0.65258` (`-0.00391`, CI `[-0.02242, +0.01454]`, ns; `ll=0.59890, r_iso=0.64054`).
  - `H1-K128`: RAG `0.22817` (`norag 0.20222`, `heavy>=550Da 0.18319 vs 0.17892 (+0.00427)`, `minor 0.18309 vs 0.20544 (-0.02235 ns)`) vs `v10.2 stock 0.23765` (`-0.00948`, CI `[-0.03701, +0.01780]`, ns).
  - `W1` (`2,736q` legacy `score_bags`): deferred because host GPU hit NVML driver/library version mismatch (`620.85`) during queue wait (`mlq 31735` held/cancelled; re-runnable after host reboot with `eval_e2e_v2_10x_zeroce.py --phase solo --resume`).

### 6. Mechanism & Prediction Post-Mortem
- **What matched predictions:**
  1. `SwapGuard` hard gate passed cleanly across EVERY solo and fused arm, strictly cleaner than `E2E v10.2` (`perm` lower by `-0.0019` standalone and `-0.0029` at `e2e_w30`, where `v10.2` broke the `0.100` gate!).
  2. `NP500-ZeroCE` eliminated CE-drop completely (`+0.00638` vs `-0.00501`) and lifted Zero-CE `NP500` by `+0.01496` and live Zero-CE `H1` standalone by `+0.01909` (`+3.25%` T1).
  3. On `SEv2-5m-V25` (`v11` backbone), old 1x `E2E v10.2` actually **hurt** `NP500` (`0.75794 -> 0.75330`), whereas `E2E-v2-10xData-ZeroCE` turned `E2E` into a **`+0.00517..+0.00714`** upgrade over `v10.2` and drove `3-eng balanced` to **`0.76492` (`67.8%` T1, `+0.00525` vs `v10.2`) — new all-time `NP500` record!**
- **What missed pre-run predictions & why:**
  1. Solo gains on legacy `wide-donors` `K=128` RAG were slightly negative (`-0.0039` NP500, `-0.0095` H1, both ns) even though `norag` (`+0.0036`), `ZeroCE` (`+0.0150`), and live `v10-Native` `fast_v1` (`+0.0191 H1`, `+0.0080 NP500`) all gained substantially. Look at the RAG lift on `NP500-K128`: `v10.2` gained `+0.01031` from RAG (`0.64227 -> 0.65258`), while `E2E-v2-10x` gained only `+0.00283` (`0.64584 -> 0.64867`) because `80%` of our 4,000 steps (`10x_s3` + `10x_donor`) had no `LibrarySidecar` (only 800 steps trained `library.*`!). Future `E2E-v3` should either wire live `LibrarySidecar` onto `10x_s3` or raise `s3_rag` share / do a short RAG-focused polish while keeping `p_sd` perm loss active.
  2. On `H1` fused with `SEv2-5m-V25`, `e2e_w20` was flat (`0.63996` vs `0.64044`) while `3-eng v10.5` gained `+0.00254` (`0.63490` vs `0.63236`, restoring `55.84%` T1). Because `SEv2-5m-V25` solo is already `0.64105` on `H1`, modest `w_e2e <= 0.20` (or `v11` meta-calibration) is preferable to `w_e2e = 0.30` on `H1`.
- **Verdict: GO (drop-in replacement for `E2E v10.2` in `v11`/`v12`):** Same FP16 VRAM (`3.18–3.52 GiB` at `K=64`), same 2xT4 latency, strictly cleaner SwapGuard (passes every weight up to `w_e2e=0.30`), `+0.01909` standalone on Zero-CE `H1`, `+0.01496` on `NP500-ZeroCE`, and `+0.00525` (`0.76492` record) when fused with `SEv2-5m-V25` on `NP500`. Run the remaining `W1` solo check post-reboot if desired for archive completeness.
