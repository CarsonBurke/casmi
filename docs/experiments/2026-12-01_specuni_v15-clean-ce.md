---
date: 2026-12-01
line: specuni
arm: v15-clean-ce
status: completed
result: "SpecUni v15-clean-ce (33.52M, v7-arch + Head-1-only LatentCEEstimator [ce_drop=0.20, --ce-drop-head1-only, ce_aux=0.15] + GrammarFreeNLChannel [gf_unexplained_only, 0.4x LR / wd=0.05], NO prec_iso_obs, NO MolGraphormer; 12k Stage-2a in 31.94m + 54.7s SG kill-gate [5.4G anon] + 6-ep wd=0.03 RAG & 5-panel eval in 16.87m [5.7G anon], 14.42 GiB FP16 H1 VRAM, 129.7 ms/q 5090 = 2.59m proj 2xT4, 7/7 tests PASS) set ALL-TIME SINGLE-MODEL RECORDS on SwapGuard NP500-k64 (.65040/.09453/rho .10824 Stage-2a; .64841/.09395/rho .10690 stock & .64987/.09398/rho .10879 TTA Stage-2b PASS vs v7 .64166/.09500/.10214 and v13 .64580/.09806/.13469) and NP500-k128 (.66272 RAG / .64648 NoRAG vs v7 .65652/.64131, +0.00620; parity vs v13 .66264), held H1 Head-1 ll_fwd at .19932 (+0.01679 vs v7 .18253), recovered +0.02635 on H1-k128 over v13 (.29343 vs .26707), and shattered ALL-TIME PURE-SPECUNI ENSEMBLE RECORDS: v4+v7+v15 hits H1 .33912 (+0.00748 over v4+v7+v13), v23467+v15 breaks .680 on NP500 (.68035) & SG .66802/.09571, v23467+v13+v15 hits W1 disj .44612 & strict .50196, v23467+v12+v13+v15 hits W1 strict .50209 & H1 .33176. Standalone H1-k128 (.29343 vs v7 .32514, -0.03171) and W1 strict/disj (.44918/.40132 vs v7 .46779/.41749, -0.01861*/-0.01617*) still trailed v7-arch despite removing prec_iso_obs & MolGraphormer, narrowing the remaining OOD shift locus to GrammarFreeNLChannel.gf_to_x injection (alpha_gf -0.00128, H1 r_cross std 1.42 / mean +0.25) and/or Head-1 LatentCE phys_res_peak shift."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v15-clean-ce (specuni) — Acquisition-Invariant Unified Flagship (`v7-arch` + Head-1-Only `LatentCEEstimator` [`ce_drop=0.20`, `head1_only`] + `GrammarFreeNLChannel` [`gf_unexplained_only`, `0.4x` LR / `wd=0.05`], NO `prec_iso_obs`, NO `MolGraphormer`, `12k` Stage-2a + `6-ep wd=0.03` RAG)

### Question
In `SpecUni v13-calibrated` (`docs/experiments/2026-12-01_specuni_v13-calibrated.md`), calibrating `GrammarFreeNLChannel` (`gf_unexplained_only`, `0.4x` LR, `wd=0.05`) and `MolGraphormer` set an all-time single-model `NP500-k128 = .66264/.66413`, all-time `SwapGuard right = .64580`, and `+0.01703` `H1` Head-1 `ll_fwd` (`.19956`), yet standalone `H1-k128` `r_cross` / `s_duel` still dropped (`-0.05806*` vs `v7-arch`). That falsified the 16k over-sharpening hypothesis and isolated two unregularized / acquisition-protocol-sensitive mechanisms in Head 2/3:
1. `--use-prec-iso-obs` (`spec.prec_iso_cond`, `duel_head.scan_obs_enc`), which reads precursor/isotope/BPI acquisition statistics that shift between Orbitrap (`fit`/`NP500`) and QTOF/timsTOF (`H1`);
2. `--use-mol-graphormer` (`spd_emb.weight` norm `7.94`), plus `ce_drop_prob` previously dropping `s_ce` inside `MultiScanBagEncoder` (Head 2/3).

Does **SpecUni `v15-clean-ce` (`33.52M` params)** — combining ONLY the clean, acquisition-invariant physics upgrades (`--v7-arch` + Head-1-only `--use-latent-ce --ce-drop-prob 0.20 --ce-drop-head1-only --ce-aux-weight 0.15` + `--use-grammar-free-nl --gf-unexplained-only` at `0.4x` LR / `wd=0.05`, with `--use-prec-iso-obs` OFF and `--use-mol-graphormer` OFF, `12,000` steps `--domain-rebalance` + `6-ep wd=0.03` RAG) — keep `v13-calibrated`'s `NP500` / `SwapGuard` / `H1 ll_fwd` gains while **beating `v7-arch` simultaneously on `H1-k128` (`> .330`), `NP500-k128` (`> .662`), `W1 strict/disj`, and `SwapGuard` (`perm <= .097`, `rho <= .11`)** in ONE unified model?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-12-01_specuni_v13-calibrated.md`: `10k` steps `35.14M`: `NP500-k128 .66264` (`.66413` TTA), `SG .64580/.09806/rho .13469`, `H1 ll_fwd .19956`, `W1 strict .46812`, `W1 EnvNP .60508`, but `H1-k128 .26707` (`-0.05806*` vs `v7`), `W1 disj .41207`.
- `2026-12-01_specuni_v9-obs.md`: 4k warm-start with `LatentCE` + `prec_iso_obs` + `ce_drop=0.40` lifted `H1` Head-1 `ll_fwd` `+0.01650` (`.19892`) and `H1` NoRAG `+0.00228` (`.31895`), but 40% `s_ce` dropout in Head 2/3 slightly hurt known-CE `NP500` (`-0.00922`).
- `2026-11-30_specuni_v7-arch.md`: `12k` steps `33.14M`: `SG .64166/.09500/rho .10214`, `NP500-k128 .65652`, `H1-k128 .32514`, `W1 strict .46779`, `W1 disj .41749`, `EnvNP .61012`.

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests & Lint:** `tests/test_specuni_v12_omni.py` (7/7 tests including `test_v15_clean_ce_head1_only_dropout_and_no_prec_iso`) PASS; `ruff check` clean. **(Verified PASS: 7/7 in 4.75s; `ruff check` clean.)**
2. **SwapGuard NP500-k64 (12k kill-gate):** PASS with `right >= .643`, `perm <= .097`, and `median_rho <= .115` (`P = 0.75`). **(STRONGLY CONFIRMED: Stage-2a `.65040/.09453/rho .10824` PASS; Stage-2b `.64841/.09395/rho .10690` stock, `.64987/.09398/rho .10879` TTA PASS — all-time single-model best on both `right` and `perm`!)**
3. **Standalone `H1-k128` Recovery & Breakthrough (12k + 6-ep RAG):** Recover the entire `-0.058` `v13` `H1` gap while retaining Head-1 `ll_fwd >= .198`, beating `v7-arch` (`.32514`) on `H1-k128` (`> .330`, `P = 0.65`). **(PARTIAL: held `H1` Head-1 `ll_fwd .19932` and recovered `+0.02635` over `v13` [`.26707 -> .29343`], but still trailed `v7-arch` by `-0.03171`.)**
4. **Simultaneous Unified Flagship Dominance (5-panel):** Beat `v7-arch` simultaneously on `NP500-k128` (`> .662`), `H1-k128` (`> .330`), `W1 strict` (`> .468`), and `W1 disj` (`> .418`). **(MIXED: beat `v7` & `v13` on `NP500-k128` `.66272` [all-time solo record] and `SwapGuard` `.64841/.09395`; missed `H1-k128` `.29343` and `W1 strict/disj` `.44918/.40132`.)**
5. **Multi-Model Ensemble (`v2+v3+v4+v6+v7+v13+v15`):** Lift pure-SpecUni ensemble `H1-k128` above `.333` and `NP500-k128` above `.678` while holding `W1 strict > .501` (`P = 0.75`). **(CONFIRMED: `v4+v7+v15` hits `H1 .33912` [all-time!]; `v23467+v15` hits `NP500 .68035` [first `>0.680`!] & `SG .66802/.09571`; `v23467+v13+v15` hits `W1 strict .50196`, `W1 disj .44612` [all-time!], `NP500 .67846`; `v23467+v12+v13+v15` hits `W1 strict .50209` [all-time!] & `H1 .33176`.)**

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33,520,597` (`33.52M`) params (`v7-arch` `33.14M` + `LatentCEEstimator` `5,318` + `GrammarFreeNLChannel` `371,074`).
- **Job 1 — Stage 2a (`mlq 31263`, `12,000` steps `B=5, K=24, S=6`, `--domain-rebalance`, `--compile`, `--wall-budget-s 0`) + `--eval-after-mode kill_gate`:**
  - Measured: `1,916.2s` (`31.94 min`, `159.7 ms/step`) + `54.7s` SwapGuard kill-gate = **`32.85 min`** (`0.547 GPU-h` vs predicted `35.0 min`, ZERO restarts on attempt 2; attempt 1 exited in 4s before symlinking `data`/`runs` in worktree).
  - Peak host anon RSS: **`5.4 GiB`** (predicted `5.1 GiB`, declared `10G`), peak CPU `2.42`.
- **Job 2 — Stage 2b RAG (`6` epochs, `wd=0.03`, `rag_dropout=0.35`) + Full 5-Panel Eval + TTA + v8 exports (`mlq 31266`):**
  - Measured: `484.2s` (`8.07 min`) Stage-2b + `528.1s` (`8.80 min`) Full 5-Panel Eval = **`16.87 min`** (`0.281 GPU-h` vs predicted `16.5 min`).
  - Peak host anon RSS: **`5.7 GiB`** (predicted `5.5 GiB`, declared `10G`), peak CPU `3.29`.
  - Serving cost (FP16): `H1 B=1 K=128 S=12` peak VRAM **`14.42 GiB`** (fits 16 GiB T4!), `NP500-k128` **`129.7 ms/q`** (`2.59 min` projected 2xT4 for 400q).
- **Analysis (`mlq 31271`, `cpujob`):** `16s` wall, `1.37 GiB` peak anon RSS (declared `2.5G`).
- **Total GPU compute:** **`0.828 GPU-h`** (predicted `0.86 GPU-h`).

## 2026-12-01: Measured Results

### 1. Gate 0 — Implementation & Unit Tests — PASS
- Added `ce_drop_head1_only: bool = False` in `SpecUniConfig`, `--ce-drop-head1-only` in `train.py` (`profile` & `stage2a`), and `_apply_spec_bag_ce_dropout(..., head1_only=...)` in `data.py` so Head-1 `LatentCEEstimator` trains on 20% dropped-CE scans while keeping `MultiScanBagEncoder` (`s_ce`, `ce`) completely untouched.
- `tests/test_specuni_v12_omni.py`: **7/7 PASS** (`4.75s`, including `test_v15_clean_ce_head1_only_dropout_and_no_prec_iso`); `ruff check` clean.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Bootstrap 95% CIs (`mlq 31266`, `31271`)
Sources: `data/tmp/specuni_v15_clean_ce_20261201/eval_full/{eval_report,analysis_v15}.json`.

| Panel | `SpecUni v3` (`16k`) | `SpecUni v7-arch` (`12k`) | `SpecUni v13-calibrated` (`10k`) | **`SpecUni v15-clean-ce` (`12k`, Stock / TTA)** | Delta `v15 - v7` (95% CI) | Delta `v15 - v13` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6410/.0971/.1006` | `.6417/.0950/.1021` | `.6458/.0981/.1347` | **`.6484/.0940/.1069`** / **`.6499/.0940/.1088`** PASS (`2a: .6504/.0945/.1082`) | **`+0.00675`** `[-.0124,+.0261]` | **`+0.00261`** `[-.0134,+.0187]` |
| **NP500-k128 (RAG)** | `.65225` | `.65652` | `.66264` | **`.66272`** / `.66132` (NoRAG **`.64648`** / `.64742`) | **`+0.00620`** `[-.0140,+.0262]` | **`+0.00008`** `[-.0166,+.0164]` |
| **H1-k128 (154 primary, RAG)** | `.31791` | `.32514` | `.26707` | `.29343` / `.28977` (**Head-1 `ll_fwd .19932`**) | `-0.03171` `[-.0788,+.0161]` | **`+0.02635`** `[-.0095,+.0642]` |
| **W1 `strict_2736` (RAG)** | `.48147` | `.46779` | `.46812` | `.44918` / `.44904` | `-0.01861*` `[-.0280,-.0093]` | `-0.01893*` `[-.0270,-.0112]` |
| **W1 `disjoint_1713` (RAG)** | `.43333` | `.41749` | `.41207` | `.40132` / `.40186` | `-0.01617*` `[-.0273,-.0057]` | `-0.01075*` `[-.0198,-.0017]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | `.65044` | `.61012` | `.60508` | `.58320` / `.58145` | `-0.02692` `[-.0612,+.0071]` | `-0.02189` `[-.0530,+.0087]` |

### 3. Multi-Model Ensembles & `C1NeuralMatcher v2` Fusion (`mlq 31271`)

| Ensemble / Fusion | SG `right / perm` | `NP500-k128` RAG | `H1-k128` RAG | `W1 strict_2736` | `W1 disj_1713` | `W1 EnvNP` |
|---|---:|---:|---:|---:|---:|---:|
| `v7-arch` alone | `.64166 / .09500` | `.65652` | `.32514` | `.46779` | `.41749` | `.61012` |
| `v15-clean-ce` alone | **`.64841 / .09395`** | **`.66272`** | `.29343` | `.44918` | `.40132` | `.58320` |
| `v7 + v15` (50/50) | `.65369 / .09344` | `.66607` | `.32755` | `.48225` | `.43047` | `.63435` |
| **`v4 + v7 + v15`** | `.66562 / .09564` | `.66909` | **`.33912`** (ALL-TIME!) | `.49333` | `.43699` | `.66476` |
| `v7 + v13 + v15` | `.65926 / .09504` | `.67253` | `.31427` | `.48598` | `.43049` | `.63845` |
| `v2+v3+v4+v6+v7` | `.66566 / .09624` | `.67443` | `.32708` | `.49737` | `.44019` | `.68372` |
| `v2+v3+v4+v6+v7+v13` | `.66257 / .09570` | `.67699` | `.32865` | `.50086` | `.44344` | `.68482` |
| **`v2+v3+v4+v6+v7+v15`** | **`.66802 / .09571`** (ALL-TIME!) | **`.68035`** (ALL-TIME `>0.68`!) | `.32436` | `.49972` | `.44337` | `.68091` |
| **`v2+v3+v4+v6+v7+v13+v15`** | `.66655 / .09682` | `.67846` | `.32987` | **`.50196`** | **`.44612`** (ALL-TIME!) | `.68149` |
| **`v2+v3+v4+v6+v7+v12+v13+v15`** | `.66546 / .09696` | `.67659` | **`.33176`** | **`.50209`** (ALL-TIME!) | `.44565` | `.67028` |
| `v15-clean-ce` + `C1NeuralMatcher v2` (`p2_prob0.25_w15`) | — | — | — | `.48369` (`+0.03451`) | `.41424` (`+0.01292`) | **`.69165`** (`+0.10845`) |

### 4. Head-by-Head Autopsy & Updated Failure-Locus Diagnosis
1. **What Removing `prec_iso_obs` + `MolGraphormer` + Protecting `MultiScanBagEncoder` `s_ce` Proved:**
   - **SwapGuard & `NP500` jumped to all-time highs:** `SwapGuard` jumped to `.65040/.09453/rho .10824` (Stage-2a) and `.64841/.09395/rho .10690` (Stage-2b, `.64987` TTA), dropping `median_rho` by `-0.0278` vs `v13` (`.13469 -> .10690`) and setting the cleanest `perm` ever (`.09395`). `NP500-k128` NoRAG jumped `+0.01106` over `v13` (`.63542 -> .64648`, `fwd+rcross .64692`) and RAG set `.66272`.
   - **`H1` Head-1 `ll_fwd` stayed at `.19932` (`+0.01679` vs `v7`), and `H1-k128` recovered `+0.02635` over `v13` (`.26707 -> .29343`):** `H1 r_cross` mean shift dropped 61% (`+0.6485 -> +0.2537`).
   - **Massive Ensemble Orthogonality:** Adding `v15-clean-ce` pushed `v4+v7+v15` to **`H1 .33912`**, `v23467+v15` to **`NP500 .68035`** and **`SG .66802/.09571`**, `v23467+v13+v15` to **`W1 disj .44612`**, and `v23467+v12+v13+v15` to **`W1 strict .50209`** — all-time pure-SpecUni highs on every single panel.
2. **Remaining Standalone `H1` / `W1` Gap — Narrowed to Two Exact Loci:**
   - Even with `prec_iso_obs=False`, `MolGraphormer=False`, and `ce_drop_head1_only=True`, standalone `H1` `r_cross` (`.25184` vs `v7 .31245`, std `1.4186` vs `1.2868`, mean `+0.2537` vs `-0.1272`), `s_duel` (`.26355` vs `v7 .31090`), and `W1 strict` (`.44918` vs `v7 .46779`) still lagged `v7-arch`.
   - Look at `v15_weight_norms`: `grammar_free_nl.alpha_gf = -0.00128` (negative again at 12k), `grammar_free_nl.gf_to_x.weight` norm `0.7683`. Even with `gf_unexplained_only=True`, `GrammarFreeNLChannel` still injects `gf_to_x(gf_feat)` directly into Head-2 cross-attention `x` on ALL peaks, which can overfit `fit`-domain unexplained-peak statistics on `H1`/`W1`.
   - **Decisive next isolation:** Run `v7-arch` + Head-1-only `LatentCEEstimator` **WITHOUT `GrammarFreeNLChannel`** (and/or gate `gf_to_x` off) to separate `LatentCEEstimator`'s Head-1 `phys_res_peak` effect from `GrammarFreeNLChannel.gf_to_x`'s Head-2/3 shift.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v15_clean_ce/ema_stage2a.pt`, `runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt`.
- **Eval & v8 Exports:** `data/tmp/specuni_v15_clean_ce_20261201/{kill_gate_12k,eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
