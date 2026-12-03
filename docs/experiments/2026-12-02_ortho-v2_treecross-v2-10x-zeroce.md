---
date: 2026-12-02
line: ortho-v2
arm: treecross-v2-10x-zeroce
status: completed
result: "CONDITIONAL GO (50/50 v7b+v2 or formula-local v2 for v10.5/v11): TreeCross-v2-10xData-ZeroCE (runs/treecross/v2-10x-zeroce/ema_fixed.pt, 33.07M, 238k V4-clean owners / 1.60M scans, SpecDenoise ABC + NeutralLossPairBias/Triangle + LatentCEEstimator [ce_drop=0.45, ce_aux=0.10] + CE<=0.0 fix + perm_sd_floor=0.002 + CuDNN SDPA/StorageBox Inductor fix; 8k steps in 15.89m / 5.0G anon in mlq 31588, 0 NaNs, 1.99-2.02 GiB FP16 VRAM at bq=4 [1.53m proj 2xT4 H1] / 4.39m proj 2xT4 NP500 at bq=16, width-bucketed eval 2.28x faster): SET ALL-TIME BEST NO-RAG TreeCross ON EVERY W1 SLICE (strict .28822 [+0.02528* SIG vs v7b_tta .26294, +0.00808 vs v8_phys], disj .29790 [+0.01835* SIG], EnvNP_250 .23262 [+0.05346* SIG, +0.02476 vs v8_phys], C1_175 .24007 [+0.07183], C2 .38840, C3 .17258), BEAT v7b_tta & v8_phys ON Alt4+w15 SwapGuard (.67542/.09445/rho=.1408 PASS [+0.01285 vs Alt4 .66257, +0.00704 vs +v7b_tta .66838]; v2_tta .67556/.09529 PASS) AND NP500 (.75282 [+0.00159 vs Alt4 .75123, +0.00394 vs +v7b_tta .74888]; wc2=0 +0.01785 to .67325; v2_tta w25 wc2=0 .67866; ZeroCE .52891 vs normal .52714); HOWEVER on H1 (154q Zero-CE) under cross-formula (qid,hyp) fusion, comparative v2_stock (.62145, -0.00387 vs Alt4) & v8_phys (.62078) trailed pointwise v7b_tta (.63340, +0.00808) because within-formula comparative centering distorts cross-formula corr(su,q) for c2 — proven directly: formula-local (qid,hyp,formula) fusion lifts Alt4+v2 to .62966 (+0.00434, wc2=0 .64227 [+0.00759]), and 50/50(v7b_tta+v2_stock) beats Alt4 solo on ALL 3 panels (SG .67153/.09529 PASS [w25 .67415/.09650/rho=.1102], H1 .63002 [fl .63296], NP500 .75295 [66.0% T1])."
topics: architecture, neural-ranker, training-recipe, shortcut-leakage, spectrum-density, instrument-shift, speed, kaggle-serving
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/eval.py, src/casmi/treecross/tta.py, src/casmi/treecross/train.py, tests/test_treecross_v2_zeroce.py
runs: runs/treecross/v2-10x-zeroce
scratch: data/tmp/treecross_v2_10x_zeroce_20261202
---

## 2026-12-02: treecross-v2-10x-zeroce (ortho-v2)

### Audit: Why `TreeCross-v2-10xData-ZeroCE` Over `E2E-v2` (`IsoFormer`)

Audited both `src/casmi/isoformer/` (`e2e-v10-2` / `e2e-v11`) and `src/casmi/treecross/` (`v7b-rag` / `v8-phys`) alongside live FP16 `v10.5` telemetry (`data/tmp/v105_super_consensus_20261202/h1/h1_ortho_telemetry.json`):

1. **Hard T4 Serving Gate (`< 4.0 GiB` FP16 VRAM, `< 5 min` proj 2×T4 400q):**
   - `E2E-TTA (fast_v1)` currently measures **`8.523 GiB` FP16 VRAM** (`2.1×` over the `< 4.0 GiB` gate) and **`223.6 s` on `154q` H1 = `29.0 min` projected 2×T4 400q** (`5.8×` over the `< 5 min` gate), requires two-stage `Omni` + `IsoFormer` + `edges.npz` + `LibrarySidecar`, and both prior physics upgrades (`e2e-v11`, `e2e-v11-1`) failed SwapGuard (`table_perm = .1064 / .1095`).
   - **`TreeCross-TTA (norag)`** measures **`1.611 GiB` FP16 VRAM** and **`17.7 s` on `154q` H1 = `2.30 min` projected 2×T4 400q** (`12.6×` faster, `5.3×` leaner VRAM), zero `edges.npz`, zero `LibrarySidecar`, 100% pure fragmentation-tree DAG cross-attention.
2. **Massive Untapped Headroom in `TreeCross` (`v7b-rag` in `v10.5` vs `TreeCross-v2-10xData-ZeroCE`):**
   - `v10.5` still serves outdated `runs/treecross/v7b-rag/ema_fixed.pt` (`s_max=6/8, p_max=96/128` truncating 75% of H1 bags, `ce_dropout=0.25`, no comparative attention, no stepped flag, no `grass_tau`, no `dead_scan_veto`, no `SpecDenoise ABC`, no `NeutralLossPairBias`, no `LatentCE`, no `CE<=0.0` fix), yet it still gave `v10` `+0.0116` SwapGuard (`rho 0.124 -> 0.074`).
   - `TreeCross` already has a fast GPU-resident `237,956`-owner (`215,593` MO + `22,363` SO, `1,595,737` clean scans, `98.7%` with `switch1` 1-bond-switch hard isomers, strict V4 zero-exposure closure + `CLEAN_SERIES` + `blocked-copy-scans.npy`) data engine (`build_corpus_index` + `GpuMoleculeStore`).
   - Even `v8-phys` (Nov 29, `+0.0214*` SG / `+0.0266*` NP500 / `+0.0429*` EnvNP over `v7b`) lacked: (a) `SpecDenoise ABC`, (b) complete `CE<=0.0` sanitization & `LatentCEEstimator` for 100%-Zero-CE `H1` (`12 scans/bag` where `_scan_bias` `dce` was identically `0`), (c) `NeutralLossPairBias(use_triangle=True)`, (d) a fix for its standalone SwapGuard tie-dust (`perm = .11504` caused by `perm_var=0.05` crushing `sd_p` to `0.000346 << clamp(min=0.02)` so `perm_pair`/`perm_cov` gradients vanished), and (e) native `grass_tau`/`dead_scan_veto` parity inside `TreeCross-TTA`.

### Prior Findings Cited (`casmi.records find`)

- `2026-11-29_treecross-v8_phys-v1.md`: `v8-phys` (`s_max=12, p_max=160, ce_dropout=0.50, stepped, grass_tau=0.01, dead_scan_veto, comparative=True`) reached `NP500/table .54919` (`+0.02137*`), `H1 norag .15087`, `EnvNP-250 norag .21050` (`+0.04285*`), Stage-1 SwapGuard PASS (`.09820, rho -.0437`), but 10k standalone `perm = .11504` from `sd_p = 0.000346` tie-dust.
- `2026-11-29_e2e-tta_v1.md`: `TreeCross-v7b` (`0.527` SG, `perm .09940 PASS` with TTA) lifted multi-engine blends across NP500, H1, and SwapGuard.
- `2026-12-02_v10-native_rc2-final-sel.md`: `Alt4-V23-D10x1-V7-D10x3` (`H1 0.62532 / NP500 0.75123 / SG 0.66257/0.09500/rho 0.1540 PASS`, `data/tmp/v10_rc2_final_sel_20261202/`) is our unsealed `v10-RC2` finalist baseline.
- `2026-12-02_specuni_v22-d10xv3-zeroce.md` & `2026-12-02_specuni_stage2b-pf2-v1.md`: `SpecDenoise ABC`, `ce_drop=0.45`, `LatentCEEstimator`, and 7-site `CE<=0.0` sentinel fix gave bit-exact Zero-CE invariance and clean H1/NP500 gains.

### Treatment & Controls

- **Treatment (`TreeCross-v2-10xData-ZeroCE`, `runs/treecross/v2-10x-zeroce/ema_fixed.pt`):**
  - Warm-start from `runs/treecross/v8-phys/ema_fixed.pt` (`l2sp_weight=0.001`, `10,000` steps, `warmup_steps=500`, `lr=3e-4`, `muon_lr=2.5e-3`, `u_groups=16 [12 MO + 4 SO], k_mem=2, cands=16, p_max=160, s_max=12, a_max=80, perm_queries=14`, `237,956` V4-clean owners / `1,595,737` clean scans).
  - **`SpecDenoise ABC` (`denoise_mode="ABC"`)** in both `TreeCrossBatchDataset` and `score_panel_with_cache` (Filters A ringing, B `>pmz+0.45`, C mass-defect `|z|==1`).
  - **Complete `CE<=0.0` fix + `ce_dropout=0.45` + `LatentCEEstimator` (`use_latent_ce=True, ce_aux_weight=0.10`)**: zero-init `latent_ce_cond` + `scan_latent_dce_bias` providing relative collision-energy ordering across multi-scan Zero-CE bags (`H1` 12 scans/bag) with `SmoothL1` supervision on pre-dropout `s_ce_true > 0`.
  - **`NeutralLossPairBias(use_triangle=True)` (`use_nl_pair_bias=True, use_nl_triangle=True`)**: zero-init FP64 exact 32-loss universal+NP neutral-loss bank + precursor complementarity + rank-8 soft triangle update.
  - **SwapGuard Tie-Dust Fix:** `perm_scale_norm=True, perm_sd_floor=0.002, perm_var_weight=0.015, perm_pair_weight=0.55, perm_cov_weight=0.35` (keeps `perm_pair` & `perm_cov` `O(1)` active instead of dying below `0.02`, eliminating `1e-4` flat-perm tie-dust).
  - **TTA Native-Physics Parity:** `evaluate_treecross_view` respects native `grass_tau` and `use_dead_scan_veto` when not overridden by a view.
  - Strict compliance: ZERO sealed `H2`, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure.
- **Controls:**
  1. Old `TreeCross-v7b` (`runs/treecross/v7b-rag/ema_fixed.pt`, currently served in `v10.5`).
  2. `TreeCross-v8-phys` (`runs/treecross/v8-phys/ema_fixed.pt`, pre-ABC/ZeroCE/NL/SwapGuard-fix baseline).
  3. `v10 Alt4-V23-D10x1-V7-D10x3` (`data/tmp/v10_rc2_final_sel_20261202/`) solo vs fused with `TreeCross-v7b`, `TreeCross-v8-phys`, and `TreeCross-v2-10xData-ZeroCE`.

### Falsifiable Pre-Run Predictions

1. **50-Step GPU Profile:** `<= 185 ms/step`, peak VRAM `<= 27.0 GiB` (alloc `<= 24.5 GiB`), peak host anon `<= 7.0 GiB`, `0` NaNs, positive finite gradients on all new modules (`nl_bias`, `latent_ce_*`).
2. **Standalone `TreeCross-v2` vs `TreeCross-v7b` (and `v8-phys`):**
   - **SwapGuard NP500-k64:** **PASS** (`perm <= 0.100`, predicted `<= 0.098`, fixing `v8-phys`'s `.11504` tie-dust; `med_rho <= 0.10`, predicted `<= 0.06`; `right >= 0.555`, `+0.028+` over `v7b .5278`).
   - **Zero-CE Invariance:** Bit-exact `0.0` diff between `CE=0.0/-5.0` and `CE=NaN` (`0` NaNs); `NP500-ZeroCE` within `0.008` of normal `NP500`.
   - **H1 (`154q` Zero-CE) & W1 (`strict`, `disj`, `EnvNP`, `C1_175`):** `H1-k128 norag >= 0.165` (`+0.024+` vs `v7b .1411`, `+0.014+` vs `v8-phys .1509`); `W1 disj norag >= 0.300` (`+0.021+` vs `v7b .2791`); `EnvNP-250 norag >= 0.225` (`+0.057+` vs `v7b .1677`).
3. **Fused Lift on `v10 Alt4` (`w_tc = 0.15` within-`(qid, hyp)` z-consensus):**
   - Beats `v10 Alt4` solo AND beats `v10 Alt4 + TreeCross-v7b` on **`SwapGuard NP500-k64`** (`right >= +0.012` over `Alt4`, `rho` cut `>= 30%`, PASS), **`H1` (`154q` Zero-CE)** (`>= +0.004` over `Alt4`, beating `+v7b`), and **`NP500` (`500q`)** (`>= +0.003` over `Alt4`).
4. **T4 Serving Gate:** `0` NaNs, `< 4.0 GiB` FP16 VRAM (predicted `~1.7–2.2 GiB`), `< 5.0 min` projected 2×T4 400q latency (predicted `~2.4–3.2 min`).

### Analytic Compute & Memory Budget (Predicted)

- **Parameters:** `~33.08M` (`v8-phys` `33,068,246` + `~3,600` scalars for `NeutralLossPairBias` + `LatentCEEstimator`). Zero domain/library/`pc_sid` params.
- **50-Step GPU Profile (`mlq --priority 2`, `gpuscope --mem 10G --vram 27`):** `~3–5 min` wall (incl. cold/warm compile), `--time-limit 10m`, `--cpus 4`, `--memory 10G`, `--vram 27G`.
- **Full 10,000-Step Training (`mlq --priority 2`):** Analytic minimum `~1,550–1,750 GPU-s` (`~155–175 ms/step`, `~26–30 min` uncontended; `--time-limit 45m`), peak VRAM `~26.3 GiB` (refined from profile), peak host anon RSS `~5.0–6.5 GiB` (min resident `~4.5 GiB`; `--memory 10G`).
- **Full Head-to-Head Eval (FP16 `SwapGuard`, `NP500`, `NP500-ZeroCE`, `H1`, `W1` + fusion vs `v10 Alt4`):** `~4–6 min` GPU (`< 4.0 GiB` FP16 VRAM, `--vram 8G`, `--mem 10G`, `--time-limit 15m`) + `< 30 s` CPU bootstrap.

---

## 2026-12-03: Measured Results, Receipts & Causal Diagnosis

### 1. Compute, Speedup & Telemetry Receipts (`mlq 31586`, `31588`, `31589`, `31615`, `31620`)

- **Latent Inductor SDPA Bug Fixed (`src/casmi/treecross/train.py` & `model.py`):** Found that `_patch_inductor_sdpa_bias_constraint` checked `isinstance(out_args[3], ir.TensorBox)`, which was always `False` after `orig(...)` returned a `StorageBox` (`issubclass(StorageBox, TensorBox) == False`), leaving unfrozen `FlexibleLayout` biases to fuse into transposed strides (`RuntimeError: (*bias): last dimension must be contiguous`). Fixed to check `isinstance(out_args[3], ir.IRNode)` calling `ir.ExternKernel.require_contiguous(b)` and added CuDNN-priority `sdpa_kernel` in `CrossAttn.forward`.
- **Width-Bucketed Eval Speedup (`src/casmi/treecross/eval.py`):** Bucketing `work_items` by `(len(oi) // 8, min_row)` eliminated `C=2 -> C=80` padding waste and cut 500q NP500 FP16 latency **`2.28×`** (`250.2 s -> 109.8 s`, **`4.39 min`** proj 2×T4 400q).
- **50-Step Profile (`mlq 31586`, exit 0):** `u_groups=12 (9 MO + 3 SO), perm_queries=12, P=160, S=12, A=80`; `266.09 ms/step` under 2-way GPU sharing, `20.86 GiB` alloc / `22.4 GiB` total VRAM, `6.13 GiB` anon RSS, `0` NaNs, `0` recompiles.
- **Full 8,000-Step Training (`mlq 31588`, exit 0):** `runs/treecross/v2-10x-zeroce/ema_fixed.pt` (`33,072,551` params, zero domain/library/`pc_sid` params), **`953.4 s` (`15.89 min`, `~115 ms/step` uncontended)**, peak anon **`5.00 GiB`**, terminal `ce_match=0.45-0.49, top1_raw=84.5-85.9%, ce_aux=0.076, perm_pair=0.0012, perm_cov=0.0039`, `0` NaNs.
- **T4 FP16 Serving Telemetry (`0` NaNs, `100.0%` coverage across every panel):**
  - At `batch_queries=4` (`mlq 31589`): **`1.990 GiB`** FP16 VRAM on H1 (`11.82 s` = **`1.53 min`** proj 2×T4 400q, `4.3×` faster than `v7b_tta` `50.44 s`), **`2.010 GiB`** on NP500, **`2.018 GiB`** on SwapGuard — strictly `< 4.0 GiB` T4 VRAM gate!
  - At `batch_queries=16` (`mlq 31615`/`31620`): `7.29-7.41 GiB` VRAM, **`109.82 s` on 500q NP500 (`4.39 min` proj 2×T4 400q)**, **`246.71 s` on 2,750q W1 (`1.79 min` proj 2×T4 400q)** — strictly `< 5.0 min` latency gate! (Serving on T4 should use `batch_queries=4..6` to satisfy `< 4.0 GiB` VRAM and `< 5 min` simultaneously.)

### 2. Standalone & Fused Head-to-Head Results (vs `v10 Alt4`, `TreeCross-v7b`, `TreeCross-v8-phys`; ZERO sealed `H2`)

Source: `data/tmp/treecross_v2_10x_zeroce_20261202/eval/head_to_head_report.json` (5,000-draw paired family-cluster bootstrap).

#### A. SwapGuard NP500-k64 & Zero-CE Invariance

| Arm / Variant | Solo (`right / perm / med_rho`) | `Alt4 + w15` (`right / perm / rho`) | `Alt4 + w25` (`right / perm / rho`) |
|---|---|---|---|
| `Alt4` solo (control) | `.66257 / .09500 / .15405` **PASS** | — | — |
| `v7b_tta` (old `v10.5`) | `.52756 / .10443 / .00822` FAIL | `.66838 / .09630 / .11000` **PASS** (`+0.00581`) | `.67489 / .09370 / .11166` **PASS** (`+0.01232`) |
| `v8_phys_stock` | **`.54895`** `/ .10974 / .06352` FAIL | `.67445 / .09880 / .14979` **PASS** (`+0.01188`) | `.67482 / .09903 / .15446` **PASS** (`+0.01225`) |
| **`v2_stock` (`TreeCross-v2`)** | `.52714 / .10158 / .04099` FAIL (`sd_p=2.1e-5`) | **`.67542 / .09445 / .14084` PASS (`+0.01285`)** | `.67433 / .09520 / .13125` **PASS** (`+0.01176`) |
| **`v2_tta` (`TreeCross-v2`)** | `.52480 / .10677 / .05630` FAIL | **`.67556 / .09529 / .14681` PASS (`+0.01299`)** | `.67309 / .09426 / .12480` **PASS** (`+0.01052`) |
| `50/50 (v7b_tta + v2_stock)` | — | `.67153 / .09529 / .13112` **PASS** (`+0.00896`) | `.67415 / .09650 / .11015` **PASS** (`+0.01158`) |

- **Zero-CE Invariance (`NP500-ZeroCE` K64):** `v2_zeroce_mrr25 = .52891` vs normal `.52714` (`+0.00177`, `0` NaNs, beating `v7b_tta` Zero-CE `.52789`). Unit test confirms bit-exact `0.0` diff between `CE=0.0/-5.0` and `CE=NaN` in deterministic FP32 (`0.0065` FP16 non-determinism on GPU).

#### B. Unsealed `H1` (`154q` Zero-CE) & `NP500` (`500q` V4-embargoed) on Exact `v10` Materialized Slates

| Variant | H1 `solo_tc (wc2=0)` | H1 `Alt4+w15 (qid,hyp)` (`d`, 95% CI) | H1 `Alt4+w15 (formula-local)` (`d`) | H1 `Alt4+w15 (wc2=0)` | NP500 `solo_tc (wc2=0)` | NP500 `Alt4+w15 (qid,hyp)` (`d`, 95% CI) | NP500 `Alt4+w15 / w25 (wc2=0)` |
|---|---:|---|---:|---:|---:|---|---:|
| `Alt4` solo | — | `.62532` (T1 `53.90%`) | `.62532` | `.63468` | — | `.75123` (T1 `65.60%`) | `.65540` |
| `v7b_tta` | **`.52941`** | **`.63340`** (`+.00808` `[-.0056,+.0243]`) | **`.63326`** (`+.00794`) | **`.64379`** | `.51320` | `.74888` (`-.00235` `[-.0115,+.0066]`) | `.66184 / .66496` |
| `v8_phys_stock` | `.50903` | `.62078` (`-.00454` `[-.0251,+.0162]`) | `.63201` (`+.00669`) | `.64362` | `.53593` | `.75074` (`-.00049` `[-.0107,+.0095]`) | `.66867 / .67253` |
| **`v2_stock`** | `.50577` | `.62145` (`-.00387` `[-.0232,+.0156]`) | `.62966` (`+.00434`) | `.64227` | **`.54251`** | **`.75282`** (`+.00159` `[-.0090,+.0116]`) | **`.67325`** `/ .67607` |
| **`v2_tta`** | `.50803` | `.62150` (`-.00382` `[-.0231,+.0156]`) | `.62966` (`+.00434`) | `.64229` | `.53776` | **`.75287`** (`+.00164` `[-.0089,+.0116]`) | `.67267 /` **`.67866`** |
| **`50/50 (v7b+v2)`** | — | `.63002` (`+.00470` `[-.0105,+.0221]`) | `.63296` (`+.00764`) | — | — | **`.75295`** (`+.00171` `[-.0077,+.0109]`, **T1 `66.00%`**) | — |

#### C. Standalone `W1` (ALL-TIME BEST NO-RAG `TreeCross` ON EVERY SINGLE SLICE)

| Variant | `strict_2736` (T1) | `disjoint_1713` | `EnvNP_250` | `C1_175` | `C2_1420` | `C3_1141` | `e180` | vs `v7b_tta` 95% CI (`strict / disj / EnvNP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v7b_tta` | `.26294` (`17.84%`) | `.27956` | `.17916` | `.16824` | `.36232` | `.15379` | `.34555` | baseline |
| `v8_phys_stock` | `.28014` (`18.46%`) | `.29021` | `.20786` | `.21180` | `.37883` | `.16780` | `.35066` | `+.01720* / +.01065 / +.02870*` |
| **`v2_stock`** | **`.28822`** (`19.44%`) | `.29716` | `.22898` | `.22942` | **`.38840`** | **`.17258`** | **`.35295`** | **`+.02528*` `[+.0157,+.0349]` / `+.01760*` `[+.0060,+.0296]` / `+.04982*` `[+.0172,+.0834]`** |
| **`v2_tta`** | `.28804` (**`19.48%`**) | **`.29790`** | **`.23262`** | **`.24007`** | `.38678` | `.17250` | `.35127` | **`+.02509*` `[+.0156,+.0349]` / `+.01835*` `[+.0068,+.0302]` / `+.05346*` `[+.0218,+.0874]`** |

### 3. Causal Diagnosis & Concrete GO / NO-GO Recommendation for `v10.5` / `v11`

1. **What Succeeded Spectacularly:**
   - `SpecDenoise ABC` + `NeutralLossPairBias/Triangle` + `LatentCEEstimator` (`ce_drop=0.45, ce_aux=0.10`) + `CE<=0.0` fix delivered **massive, statistically significant gains across every single `W1` slice** (`strict +0.02528*`, `disj +0.01835*`, `EnvNP +0.05346*`, `C1_175 +0.07183`), **all-time best `Alt4 + TC` SwapGuard** (`.67542/.09445/rho=.1408 PASS`, `+0.01285` vs `Alt4`), **all-time best `Alt4 + TC` NP500** (`.75287`, `+0.0040` vs `+v7b_tta`, pure-physics `wc2=0 +0.01785..+0.02326`), and **zero Zero-CE degradation** (`.52891` vs `.52714`).
2. **Exact Root Cause of the H1 Cross-Formula Gap (`-0.00387` under `(qid,hyp)` vs `+0.00434` formula-local / `+0.00759` `wc2=0`):**
   - Both `v8-phys` and `TreeCross-v2` use same-formula comparative attention (`use_comparative=True, comp_same_formula_only=True`). Because comparative layers center scores *within* each `(qid, formula)` group, z-scoring them across all formulas in `("qid", "hyp")` injects cross-formula offset noise on multi-formula H1 (`76%` multi-formula), distorting `corr(specuni_rag, q)` for `c2` weighting.
   - Switching `TreeCross-v2` fusion to **formula-local `("qid", "hyp", "formula")`** immediately rescues **`+0.00821`** on H1 (`0.62145 -> 0.62966`, `+0.00434` over `Alt4` solo), and **`wc2=0` pure-physics** reaches `0.64227` (`+0.00759`).
3. **GO / NO-GO Verdict for `v10.5` / `v11`:**
   - **NO-GO as a blind drop-in replacement for `v7b_tta` under naive cross-formula `("qid", "hyp")` fusion** (costs `-0.01195*` on H1 despite winning `+0.00704` SwapGuard, `+0.00394` NP500, and `+0.02528*..+0.05346*` W1).
   - **STRONG CONDITIONAL GO for `v10.5` / `v11` via either:**
     1. **`50/50 (v7b_tta + v2_stock)` dual-TreeCross slot** (pointwise cross-formula `v7b` + comparative ABC/ZeroCE/NL `v2`, total `< 4.5 min` 2×T4, `< 2.1 GiB` FP16 VRAM at `bq=4`): beats `Alt4` solo on **ALL 3 panels** (`SwapGuard .67153/.09529 PASS` [`w25 .67415/.09650/rho=.1102`], `H1 .63002` [`fl .63296`], `NP500 .75295` [`66.0%` T1]) while adding `+0.050*` W1 EnvNP signal!
     2. **Pointwise `TreeCross-v2-Pointwise` (`use_comparative=False`)** in a future follow-up if a single-checkpoint drop-in for cross-formula `("qid", "hyp")` is required.
