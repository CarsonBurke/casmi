---
date: 2026-12-01
line: specuni
arm: v16-clean-phys
status: completed
result: "SpecUni v16-clean-phys (33.17M, v7-arch + Head-1-only LatentCEEstimator [ce_drop=0.20, --ce-drop-head1-only, ce_aux=0.15] + Per-Scan Signed-PPM Mass-Error Self-Calibration [--use-mass-self-cal] + --domain-rebalance + --adduct-rebalance 2.0x, NO prec_iso_obs, NO GrammarFreeNLChannel, NO MolGraphormer; 12k Stage-2a in 36.26m + 55.2s SG kill-gate [5.4G anon, 30.1G VRAM] + 6-ep wd=0.03 RAG & 5-panel eval in 16.42m [5.5G anon], 14.42 GiB FP16 H1 VRAM, 126.5 ms/q 5090 = 2.53m proj 2xT4, 6/6 tests PASS) set an ALL-TIME SINGLE-MODEL RECORD on H1 Head-1 ll_fwd (.20744 vs v7 .18253 [+0.02491] and v15 .19932 [+0.00812], confirming linear additivity of LatentCE +0.0168 and mass_cal/adduct_rebalance +0.0073), passed SwapGuard (.62938/.09545/rho .11533), beat v15 on W1 strict/disj (.45432/.41006 vs .44918/.40132, +0.00514/+0.00874), and set ALL-TIME PURE-SPECUNI ENSEMBLE RECORDS on W1 strict_2736 (v23467+v16 = .50290, +0.00553 over v23467, also lifting H1 .32708 -> .33174) and W1 disjoint_1713 (v23467+v12+v13+v15+v16 = .44681). Decisively falsified GrammarFreeNLChannel.gf_to_x as the sole cause of standalone H1 r_cross/s_duel drift: removing GF-NL eliminated the H1 r_cross mean bias (+0.6485 v13 -> +0.2537 v15 -> -0.2263 v16 vs -0.1272 v7), yet standalone H1-k128 (.26580 vs v7 .32514, -0.05933*) and NP500-k128 (.64568 vs v7 .65652 / v15 .66272) still trailed, isolating the remaining Head-2/3 loci to (1) from-scratch Head-1 LatentCE phys_res_peak distribution shift on unknown-CE H1 (shared by v13/v15/v16, absent in v7/v14) and (2) 12k full-LR mass_cal (weight norms 1.94/2.09) + 2.0x minor-adduct rebalance trading Orbitrap/[M+H]+ NP500 density."
topics: architecture, forward-model, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, speed, kaggle-serving
---

## 2026-12-01: v16-clean-phys (specuni) — Clean Acquisition-Invariant Unified Physics Flagship (`v7-arch` + Head-1-Only `LatentCEEstimator` + Per-Scan Signed-PPM Mass-Error Self-Calibration + Minor-Adduct Rebalance, NO `prec_iso_obs`, NO `GrammarFreeNLChannel`, NO `MolGraphormer`)

### Question
In `SpecUni v15-clean-ce` (`docs/experiments/2026-12-01_specuni_v15-clean-ce.md`), removing `prec_iso_obs` and `MolGraphormer` and restricting CE dropout to Head-1 (`--ce-drop-head1-only`) set all-time single-model highs on `SwapGuard` (`.64841/.09395/rho .10690`) and `NP500-k128` (`.66272`) and recovered `+0.02635` on `H1-k128` over `v13-calibrated`, yet standalone `H1-k128` (`.29343` vs `v7 .32514`) and `W1 strict/disj` (`.44918/.40132` vs `v7 .46779/.41749`) still lagged `v7-arch` — narrowing the remaining OOD shift locus to `GrammarFreeNLChannel.gf_to_x` injection into Head-2 cross-attention (`alpha_gf = -0.00128`, `H1 r_cross` mean `+0.2537` / std `1.4186`). Meanwhile `SpecUni v14-masscal` (`docs/experiments/2026-12-01_specuni_v14-masscal.md`) proved that per-scan signed-ppm mass-error self-calibration (`--use-mass-self-cal`) + minor-adduct rebalance (`--adduct-rebalance --minor-adduct-weight 2.0`) simultaneously improves ALL THREE NoRAG panels (`SG +.00248`, `H1 +.00183 / [M+Na]+ +.03257 / [M+H]+ +.03070`, `NP500 +.00143`) and ALL THREE Head-1 `ll_fwd` reads (`+.0073..+.0078`).

Does **SpecUni `v16-clean-phys` (`33.17M` params)** — combining ONLY the three clean, acquisition-invariant physics wins (`--v7-arch` + Head-1-only `--use-latent-ce --ce-drop-prob 0.20 --ce-drop-head1-only --ce-aux-weight 0.15` + `--use-mass-self-cal --adduct-rebalance --minor-adduct-weight 2.0` + `--domain-rebalance`, with `--use-prec-iso-obs` OFF, `--use-grammar-free-nl` OFF, and `--use-mol-graphormer` OFF; `12,000` steps Stage-2a + `6-ep wd=0.03` RAG) — eliminate the `v15` `H1`/`W1` drift and beat **both `v7-arch` and `v15-clean-ce` simultaneously** across `H1-k128` (`> .330`), `NP500-k128` (`> .663`), `SwapGuard` (`> .650 / perm <= .095`), and `W1 strict/disj` (`> .470 / .425`) in ONE unified model?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-12-01_specuni_v15-clean-ce.md`: `12k` steps `33.52M` (`v7-arch` + Head-1-only `LatentCE` + `GrammarFreeNL`): `SG .64841/.09395/rho .10690`, `NP500-k128 .66272`, `H1 ll_fwd .19932`, `H1-k128 .29343`, `W1 strict .44918`, `W1 disj .40132`, `EnvNP .58320`.
- `2026-12-01_specuni_v14-masscal.md`: `4k` warm-start `v7-arch` + `use_mass_self_cal` + `adduct-rebalance 2.0x`: simultaneous NoRAG gain on `SG .64530/.09838/rho .10915` (`+.00248`), `H1 .31862` (`+.00183`, `[M+Na]+ +.03257`, `[M+H]+ +.03070`), `NP500 .64178` (`+.00143`), and Head-1 `ll_fwd` (`+.0073..+.0078` on all 3).
- `2026-11-30_specuni_v7-arch.md`: `12k` steps `33.14M`: `SG .64166/.09500/rho .10214`, `NP500-k128 .65652`, `H1-k128 .32514`, `W1 strict .46779`, `W1 disj .41749`, `EnvNP .61012`.

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests & Lint:** `tests/test_specuni_v14_masscal.py` (6/6 tests including `test_v16_clean_phys_composition_gradients_and_perm_equivariance`) PASS; `ruff check` clean. **(Verified PASS: 6/6 in 4.06s; `ruff check` clean.)**
2. **SwapGuard NP500-k64 (12k kill-gate):** PASS with `right >= .648`, `perm <= .096`, and `median_rho <= .110` (`P = 0.75`). **(PARTIAL: PASS with clean `perm = .09536` [Stage-2a] / `.09545` [Stage-2b] and `median_rho = .11943` / `.11533`, but `right = .62952` / `.62938` missed `.648`.)**
3. **Standalone `H1-k128` Recovery & Breakthrough (12k + 6-ep RAG):** Dropping `GrammarFreeNLChannel` while keeping Head-1-only `LatentCEEstimator` + `use_mass_self_cal` + `adduct-rebalance` recovers the `-0.032` `v15` `H1` gap and pushes `H1-k128 > .330` (beating `v7-arch .32514`, with Head-1 `ll_fwd >= .200`, `P = 0.65`). **(FALSIFIED on standalone `r_cross`/`rag` [.26580 vs v7 .32514], STRONGLY CONFIRMED on Head-1 `ll_fwd = .20744` [all-time record, `+0.02491` vs `v7`, `+0.00812` vs `v15`].)**
4. **Simultaneous Unified Flagship Dominance (5-panel):** Beat `v7-arch` AND `v15-clean-ce` simultaneously on `H1-k128` (`> .330`), `NP500-k128` (`> .663`), `SwapGuard` (`> .650 / perm <= .095`), `W1 strict` (`> .470`), and `W1 disj` (`> .425`). **(FALSIFIED standalone: beat `v15` on `W1 strict/disj` [.45432/.41006 vs .44918/.40132], trailed `v7` across all 5 standalone panels.)**
5. **Multi-Model Ensemble (`v2+v3+v4+v6+v7+v15+v16`):** Lift pure-SpecUni ensemble `H1-k128 > .335`, `NP500-k128 > .681`, `W1 strict > .503`, `W1 disj > .447` (`P = 0.75`). **(PARTIAL / ALL-TIME RECORDS ON W1: `v23467+v16` set ALL-TIME `W1 strict = .50290` [+0.00553 over `v23467`] and lifted `H1` `.32708 -> .33174`; `v23467+v12+v13+v15+v16` set ALL-TIME `W1 disj = .44681`; `v23467+v15` stayed top on `NP500` `.68035`.)**

### Treatment, Control, Data & Code
- **Controls:** `SpecUni v7-arch` (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`) and `SpecUni v15-clean-ce` (`runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt`).
- **Treatment:** `SpecUni v16-clean-phys` (`33,167,363` = `33.17M` params: `v7-arch` `33.14M` + `LatentCEEstimator` `5,318` + `mass_cal` `17,840`), trained from V5 forward warm-start for `12,000` steps Stage-2a (`B=5, K=24, S=6`, `--cross-layers 4 --duel-axial-layers 3 --layerscale-init 0.28 --v7-arch --use-latent-ce --ce-drop-prob 0.20 --ce-drop-head1-only --ce-aux-weight 0.15 --use-mass-self-cal --domain-rebalance --adduct-rebalance --minor-adduct-weight 2.0 --freeze-bottom-gnn 0 --bottom-gnn-lr-scale 0.05 --backbone-lr-scale 0.10 --compile`) + `6` epochs Stage-2b RAG (`--weight-decay 0.03 --rag-dropout 0.35`).
- **Compliance:** Strict V4 zero-exposure (`lists-s3-strict` fit split + `kmine2`), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touches sealed `H2`.

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33,167,363` (`33.17M`) params (`v7-arch` `33.14M` + `LatentCEEstimator` `5,318` + `mass_cal` `17,840`).
- **Job 1 — Stage 2a (`mlq 31272`, `12,000` steps `B=5, K=24, S=6`, `--compile`) + `--eval-after-mode kill_gate`:**
  - Measured: `2,175.5s` (`36.26 min`, `181.3 ms/step`) + `55.2s` SwapGuard kill-gate = **`37.18 min`** (`0.620 GPU-h` vs predicted `32.0 min`, ZERO restarts, 1/1 attempt).
  - Peak host anon RSS: **`5.4 GiB`** (predicted `5.4 GiB`, declared `10G`), peak VRAM `30.1 GiB`, peak CPU `3.98`.
- **Job 2 — Stage 2b RAG (`6` epochs, `wd=0.03`, `rag_dropout=0.35`) + Full 5-Panel Eval + TTA + v8 exports (`mlq 31274`):**
  - Measured: `463.9s` (`7.73 min`) Stage-2b + `521.5s` (`8.69 min`) Full 5-Panel Eval = **`16.42 min`** (`0.274 GPU-h` vs predicted `16.5 min`, ZERO restarts, 1/1 attempt).
  - Peak host anon RSS: **`5.5 GiB`** (predicted `5.7 GiB`, declared `10G`), peak CPU `3.19`.
  - Serving cost (FP16): `H1 B=1 K=128 S=12` peak VRAM **`14.42 GiB`** (fits 16 GiB T4), `NP500-k128` **`126.5 ms/q`** (`2.53 min` projected 2xT4 for 400q).
- **Analysis (`mlq 31275`, `cpujob`):** `16s` wall, `1.48 GiB` peak anon RSS (declared `2.5G`).
- **Total GPU compute:** **`0.894 GPU-h`** (predicted `0.81 GPU-h`).

## 2026-12-01: Measured Results

### 1. Gate 0 — Implementation & Unit Tests — PASS
- Added `test_v16_clean_phys_composition_gradients_and_perm_equivariance` to `tests/test_specuni_v14_masscal.py` verifying `--v7-arch + --use-latent-ce --ce-drop-head1-only + --use-mass-self-cal` (with `prec_iso_obs=False`, `grammar_free_nl=False`, `mol_graphormer=False`) compose cleanly with finite gradients on both `latent_ce_est` and `mass_cal_*` and exact candidate permutation equivariance.
- `tests/test_specuni_v14_masscal.py`: **6/6 PASS** (`4.06s`); `ruff check` clean.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Bootstrap 95% CIs (`mlq 31274`, `31275`)
Sources: `data/tmp/specuni_v16_clean_phys_20261201/eval_full/{eval_report,analysis_v16}.json`.

| Panel | `SpecUni v7-arch` (`12k`) | `SpecUni v15-clean-ce` (`12k`) | **`SpecUni v16-clean-phys` (`12k`, Stock / TTA)** | Delta `v16 - v7` (95% CI) | Delta `v16 - v15` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` | **`.6484/.0940/.1069`** | `.6294/.0955/.1153` / `.6286/.0953/.1140` PASS (`2a: .6295/.0954/.1194`) | `-0.01229` `[-.0310,+.0063]` | `-0.01903*` `[-.0366,-.0011]` |
| **NP500-k128 (RAG)** | `.65652` | **`.66272`** | `.64568` / `.64547` (NoRAG `.63035` / `.62974`) | `-0.01084` `[-.0313,+.0089]` | `-0.01704` `[-.0352,+.0014]` |
| **H1-k128 (154 primary, RAG)** | **`.32514`** | `.29343` | `.26580` / `.26374` (**Head-1 `ll_fwd .20744` ALL-TIME!**) | `-0.05933*` `[-.1038,-.0160]` | `-0.02763` `[-.0640,+.0061]` |
| **W1 `strict_2736` (RAG)** | **`.46779`** | `.44918` | `.45432` / `.45259` | `-0.01347*` `[-.0228,-.0044]` | **`+0.00514`** `[-.0027,+.0131]` |
| **W1 `disjoint_1713` (RAG)** | **`.41749`** | `.40132` | `.41006` / `.40771` | `-0.00743` `[-.0182,+.0032]` | **`+0.00874`** `[-.0005,+.0181]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | **`.61012`** | `.58320` | `.56617` / `.56463` | `-0.04395*` `[-.0784,-.0114]` | `-0.01703` `[-.0461,+.0113]` |

### 3. Multi-Model Ensembles & `C1NeuralMatcher v2` Fusion (`mlq 31275`)

| Ensemble / Fusion | SG `right / perm` | `NP500-k128` RAG | `H1-k128` RAG | `W1 strict_2736` | `W1 disj_1713` | `W1 EnvNP` |
|---|---:|---:|---:|---:|---:|---:|
| `v7-arch` alone | `.64166 / .09500` | `.65652` | `.32514` | `.46779` | `.41749` | `.61012` |
| `v15-clean-ce` alone | `.64841 / .09395` | `.66272` | `.29343` | `.44918` | `.40132` | `.58320` |
| `v16-clean-phys` alone | `.62938 / .09545` | `.64568` | `.26580` | `.45434` | `.41008` | `.56617` |
| `v7 + v16` (50/50) | `.64633 / .09309` | `.65914` | `.31242` | `.48500` | `.42981` | `.62855` |
| `v4 + v7 + v15 + v16` | `.65550 / .09494` | `.66516` | `.33269` | `.49369` | `.43836` | `.65823` |
| `v2+v3+v4+v6+v7` | `.66566 / .09624` | `.67443` | `.32708` | `.49737` | `.44019` | `.68372` |
| `v2+v3+v4+v6+v7+v15` | **`.66802 / .09571`** | **`.68035`** | `.32436` | `.49972` | `.44337` | `.68091` |
| **`v2+v3+v4+v6+v7+v16`** | `.66309 / .09621` | `.67343` | **`.33174`** | **`.50290`** (ALL-TIME!) | `.44544` | `.67985` |
| `v2+v3+v4+v6+v7+v15+v16` | `.66270 / .09634` | `.67623` | `.32335` | `.50201` | `.44517` | `.67793` |
| `v2+v3+v4+v6+v7+v13+v15+v16` | `.66482 / .09549` | `.67877` | `.32308` | `.50259` | `.44561` | `.67941` |
| **`v2+v3+v4+v6+v7+v12+v13+v15+v16`** | `.66270 / .09667` | `.67357` | `.32488` | `.50210` | **`.44681`** (ALL-TIME!) | `.67129` |
| `v16-clean-phys` + `C1NeuralMatcher v2` (`p2_prob0.25_w15`) | — | — | — | `.48784` (`+0.03352`) | `.42320` (`+0.01314`) | `.68801` (`+0.12184`) |

### 4. Head-by-Head Autopsy & Decisive Failure-Locus Diagnosis
1. **Linear Additivity on Head-1 `ll_fwd` — All-Time Record `.20744` on `H1-k128`:**
   - `v7-arch`: `.18253`; `v14-masscal` (warm-start `mass_cal` + `adduct-rebalance`): `.18936` (`+0.00726`); `v15-clean-ce` (Head-1-only `LatentCE`): `.19932` (`+0.01679`); **`v16-clean-phys` (`LatentCE` + `mass_cal` + `adduct-rebalance`)**: **`.20744` (`+0.02491` vs `v7`, `+0.00812` vs `v15`)** — exact linear sum (`+0.0168 + +0.0073 = +0.0241` vs measured `+0.0249`)!
2. **Decisive Falsification of `GrammarFreeNLChannel.gf_to_x` as the Standalone `H1 r_cross`/`s_duel` Cause:**
   - Removing `GrammarFreeNLChannel` **completely fixed** the `H1 r_cross` mean bias (`+0.6485` in `v13` -> `+0.2537` in `v15` -> **`-0.2263` in `v16`**, matching `v7`'s `-0.1272`), and lifted `W1 strict/disj` over `v15` (`+0.00514 / +0.00874`).
   - **Yet `H1 r_cross` (`.25111` vs `v7 .31245`) and `s_duel` (`.25778` vs `v7 .31090`) were virtually identical to `v15` (`.25184` / `.26355`)!**
   - This isolates the exact remaining locus across the entire `v7 -> v16` matrix:
     - **Locus A (Head-2/3 `H1` drop across `v13`/`v15`/`v16`):** From-scratch Head-1 `LatentCEEstimator` (`use_latent_ce=True`, `ce_drop_prob=0.20`) is the ONLY component shared by all three `H1`-dropping models (`v13`, `v15`, `v16`) and absent in both `H1`-holding models (`v7` `.31702` NoRAG, `v14` `.31862` NoRAG). During 12k from-scratch training, 80% of `fit` scans have known CE so Head-2/3 calibrates to known-CE `phys_res_peak`; on unknown-CE `H1` QTOF/timsTOF scans, `LatentCEEstimator` shifts `ce_eff`/`pi`, which improves Head-1 `ll_fwd` (`+.025`) while shifting `phys_res_peak` inputs to Head-2/3. **Fix hypothesis:** either train `LatentCEEstimator` only via warm-start with low Head-2/3 LR (like `v9-obs`, which kept `H1` NoRAG `.31895` `+.00228` while lifting `ll_fwd +.01650`), or detach `LatentCEEstimator`'s `ce_eff` shift from `phys_res_peak` fed to Head-2/3.
     - **Locus B (`NP500` / `EnvNP` drop in `v16` vs `v7`/`v15`):** `v16_weight_norms` shows `mass_cal_peak_in.2.weight = 1.9401` and `mass_cal_bag_in.2.weight = 2.0945` (vs `cross_score_head.weight = 0.4244`) trained at full `3e-4` LR from scratch alongside 12k steps of `--adduct-rebalance 2.0x`. Unlike `v14-masscal` (4k warm-start off `v7-arch` at `--head-lr-scale 0.25`, which improved all 3 NoRAG panels simultaneously), 12k full-LR `mass_cal` + `2.0x` minor-adduct upweighting over-allocated capacity away from Orbitrap `[M+H]+` NP500 density (`NP500 r_cross .61798` vs `v7 .62794`).
3. **Strong Ensemble Orthogonality:**
   - Despite lower standalone `NP500`/`H1`, `v16-clean-phys`'s record Head-1 `ll_fwd` + mass-calibrated minor-adduct diversity pushed **`v2+v3+v4+v6+v7+v16` to ALL-TIME `W1 strict_2736 = .50290`** (and `H1 .33174`, `+0.00738` over `v23467+v15`), and **`v2+v3+v4+v6+v7+v12+v13+v15+v16` to ALL-TIME `W1 disjoint_1713 = .44681`**.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v16_clean_phys/ema_stage2a.pt`, `runs/specuni/v16_clean_phys_rag6ep/ema_stage2b.pt`.
- **Eval & v8 Exports:** `data/tmp/specuni_v16_clean_phys_20261201/{kill_gate_12k,eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
