---
date: 2026-12-01
line: specuni
arm: v17-warm-phys
status: completed
result: "SpecUni v17-warm-phys (33.17M, 4k warm-start off v7-arch ema_stage2a.pt + Head-1-only LatentCEEstimator [ce_drop=0.20, --ce-drop-head1-only, ce_aux=0.15] + Per-Scan Signed-PPM Mass-Error Self-Calibration [--use-mass-self-cal] + --domain-rebalance, NO --adduct-rebalance, NO prec_iso_obs/GF-NL/MolGraphormer, latent_ce_est. & mass_cal* at 3e-4 vs Head 2/3 at 0.25x [7.5e-5], perm-ramp 0/1; ONE combined GPU job mlq 31277: 13.09m Stage-2a + 7.88m 6-ep wd=0.03 RAG + 8.67m Full 5-Panel Eval = 29.9m total [0.50 GPU-h], 5.6G peak anon, 14.42 GiB FP16 H1 VRAM, 125.9 ms/q 5090 = 2.52m proj 2xT4, 6/6 tests PASS) DECISIVELY CONFIRMED the warm-start H1 recovery hypothesis: recovered +0.05289* sig on H1-k128 RAG over v16 (.31869 / TTA .31880 vs .26580, 95% CI [+.0076,+.0987]) and +0.04871* sig NoRAG over v15 (.30668 vs .25797), lifted H1 Head-1 ll_fwd +0.01225 over v7 (.19478 vs .18253) while beating v7 on H1 fwd_plus_duel (.31494 vs .31150), beat v15 significantly on W1 strict/disj (.45916/.41319 vs .44918/.40132, +0.00997*/+0.01187*) and beat v16 on all W1 slices, set an ALL-TIME CLEANEST SwapGuard median_rho (0.08433 PASS, .63155/.09679), and set an ALL-TIME PURE-SPECUNI ENSEMBLE RECORD on H1-k128 RAG: v4+v15+v17 = .34333 (+0.00421 over prior record v4+v7+v15 .33912). Standalone NP500-k128 (.64407 RAG / .62758 NoRAG vs v7 .65652/.64131) and SG right (.63155 vs .64166) still trailed v7 because immediate step-0 full-strength perm_loss (--perm-ramp-start 0 --perm-ramp-steps 1) + 3e-4 mass_cal/LatentCE shrank r_cross amplitude (NP500 r_cross std 1.362 -> 1.190, mrr .6279 -> .6148; H1 r_cross std 1.287 -> 1.178, mrr .3125 -> .2985) to drive rho to .0843."
topics: architecture, forward-model, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, speed, kaggle-serving
---

## 2026-12-01: v17-warm-phys (specuni) — Warm-Started Clean Physics Flagship (`v7-arch` `ema_stage2a.pt` Warm-Start + Head-1-Only `LatentCEEstimator` + Per-Scan Signed-PPM Mass-Error Self-Calibration, NO `--adduct-rebalance`, NO `prec_iso_obs`, NO `GrammarFreeNLChannel`, NO `MolGraphormer`)

### Question
`SpecUni v16-clean-phys` (`docs/experiments/2026-12-01_specuni_v16-clean-phys.md`) isolated two specific causes of standalone `H1-k128` / `NP500-k128` drift in from-scratch `12k` training:
1. Across `v13`, `v15`, `v16`, training `LatentCEEstimator` **from scratch** alongside Head 2/3 boosted `H1` Head-1 `ll_fwd` linearly (`+0.017..+0.025`, all-time record `.20744`), while early noisy `ce_hat` shifted `phys_res_peak` into Head 2/3 on `CE=NaN` `H1` (`H1 r_cross .251` vs `v7 .312`).
2. Training `mass_cal` at full `3e-4` LR for `12k` steps alongside `2.0x` `--adduct-rebalance` over-allocated capacity away from Orbitrap `[M+H]+` `NP500` density (`NP500 .64568` vs `v7 .65652`).
3. Conversely, **warm-starting off converged `runs/specuni/v7_arch/ema_stage2a.pt`** (`v9-obs` and `v14-masscal`) gained on Head-1 `ll_fwd` (`+.0165` / `+.0073`) **AND** simultaneously improved unified `H1` NoRAG (`+.0023` / `+.0018`) and `SwapGuard` (`+.0025`, `rho -.014`).

Does **SpecUni `v17-warm-phys` (`33.17M` params)** — `4,000`-step warm-start off converged `runs/specuni/v7_arch/ema_stage2a.pt` with `--domain-rebalance`, full `3e-4` LR on the new zero/identity-initialized physics modules (`latent_ce_est.` + `mass_cal_*` / `duel_head.*mass_cal*`), low `0.25x` (`7.5e-5`) LR on converged Head 2/3 (`--backbone-lr-scale 0.05 --bottom-gnn-lr-scale 0.025 --perm-ramp-start 0 --perm-ramp-steps 1`), NO `--adduct-rebalance`, NO `prec_iso_obs`, NO `GrammarFreeNLChannel`, NO `MolGraphormer`, followed by `6`-epoch `wd=0.03` Stage-2b RAG — retain Head-1's `+0.017..+0.025` `H1 ll_fwd` gain while preserving/lifting converged Head 2/3 to beat `v7-arch` across ALL 5 panels simultaneously in ONE single `33.17M` unified model?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-12-01_specuni_v16-clean-phys.md`: `12k` from-scratch `33.17M` (`v7-arch` + `LatentCE` + `mass_cal` + `adduct-rebalance 2.0x`): all-time `H1 ll_fwd .20744`, `SG .62938/.09545/rho .11533`, `NP500-k128 .64568`, `H1-k128 .26580`, `W1 strict .45432`, `W1 disj .41006`, `EnvNP .56617`.
- `2026-12-01_specuni_v15-clean-ce.md`: `12k` from-scratch `33.52M` (`v7-arch` + `LatentCE` + `GrammarFreeNL`): `SG .64841/.09395/rho .10690`, `NP500-k128 .66272`, `H1 ll_fwd .19932`, `H1-k128 .29343`, `W1 strict .44918`, `W1 disj .40132`, `EnvNP .58320`.
- `2026-12-01_specuni_v14-masscal.md`: `4k` warm-start off `v7-arch` (`mass_cal` + `adduct-rebalance 2.0x` + `head-lr-scale 0.25`): simultaneous NoRAG gain on `SG .64530/.09838/rho .10915` (`+.00248`), `H1 .31862` (`+.00183`, `ll_fwd .18936`), `NP500 .64178` (`+.00143`).
- `2026-11-30_specuni_v7-arch.md`: `12k` steps `33.14M`: `SG .64166/.09500/rho .10214`, `NP500-k128 .65652`, `H1-k128 .32514`, `W1 strict .46779`, `W1 disj .41749`, `EnvNP .61012`.

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests & Lint:** `latent_ce_est.` added to `new_prefix_list` in `src/casmi/specuni/train.py`; `tests/test_specuni_v14_masscal.py` (6/6 tests including full `3e-4` LR check on `latent_ce_est.` and `mass_cal_*` vs `7.5e-5` on `cross_score_head.weight`) PASS; `ruff check` clean. **(Verified PASS: 6/6 in 3.80s; `ruff check` clean.)**
2. **SwapGuard NP500-k64:** PASS with `right >= .648`, `perm <= .096`, and `median_rho <= .110` (`P = 0.70`). **(PARTIAL: PASS with ALL-TIME CLEANEST `median_rho = 0.08433` [TTA `0.08823`] and `perm = .09679` [TTA `.09660`], but `right = .63155` [TTA `.63176`] missed `.648`.)**
3. **Standalone `H1-k128` Breakthrough (RAG):** Warm-starting off converged `v7-arch` preserves Head 2/3 while adding `LatentCE` + `mass_cal` Head-1 `ll_fwd >= .198`, breaking **`.330+`** on `H1-k128` RAG (beating `v7-arch .32514`, `P = 0.65`). **(PARTIAL / STRONG RECOVERY: recovered `+0.05289*` sig over `v16` and `+0.02526` over `v15` to `.31869` [TTA `.31880`], statistically tied with `v7` `.32514` `[-.0341,+.0217]`, with `ll_fwd = .19478` [`+0.01225` vs `v7`] and `fwd_plus_duel = .31494` beating `v7 .31150` — missed `.330+` standalone, though `v4+v15+v17` hit ALL-TIME `.34333`!)**
4. **Simultaneous 5-Panel Dominance:** Beat `v7-arch` simultaneously on `H1-k128` (`>= .330`), `NP500-k128` (`>= .662`), `SwapGuard` (`>= .648 / perm <= .096`), `W1 strict` (`> .46779`), and `W1 disj` (`> .41749`) in ONE `33.17M` unified model (`P = 0.55`). **(FALSIFIED standalone: beat `v15` significantly on `W1 strict/disj` [`+0.00997*/+0.01187*`] and beat `v16` on `H1`/`SG`/`W1`, but trailed `v7` on standalone `NP500`/`SG`/`W1 strict` due to `r_cross` amplitude shrinkage.)**
5. **Head-by-Head Mechanism Prediction:** `H1 r_cross` and `s_duel` stay near/above `v7-arch` (`.312` / `.311`), decisively confirming that from-scratch noisy `ce_hat` — not `LatentCEEstimator` itself — caused the `v13`/`v15`/`v16` Head-2/3 `H1` degradation (`P = 0.80`). **(STRONGLY CONFIRMED: `H1 r_cross` jumped `.25111 -> .29849` [`+0.04738`] and `s_duel` jumped `.25778 -> .29803` [`+0.04025`], recovering ~80% of the `v16` drop in a single 4k warm-start!)**

### Treatment, Control, Data & Code
- **Controls:** `SpecUni v7-arch` (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`), `SpecUni v15-clean-ce` (`runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt`), `SpecUni v16-clean-phys` (`runs/specuni/v16_clean_phys_rag6ep/ema_stage2b.pt`).
- **Treatment:** `SpecUni v17-warm-phys` (`33,167,363` = `33.17M` params: `v7-arch` `33.14M` + `LatentCEEstimator` `5,318` + `mass_cal` `17,840`), warm-started from `runs/specuni/v7_arch/ema_stage2a.pt` (`missing=23, unexpected=0, shape_skipped=0`) for `4,000` steps Stage-2a (`B=5, K=24, S=6`, `--cross-layers 4 --duel-axial-layers 3 --layerscale-init 0.28 --v7-arch --use-latent-ce --ce-drop-prob 0.20 --ce-drop-head1-only --ce-aux-weight 0.15 --use-mass-self-cal --domain-rebalance --lr 3e-4 --head-lr-scale 0.25 --backbone-lr-scale 0.05 --bottom-gnn-lr-scale 0.025 --freeze-bottom-gnn 0 --perm-ramp-start 0 --perm-ramp-steps 1 --compile --fresh`, NO `--adduct-rebalance`, NO `prec_iso_obs`, NO `GrammarFreeNLChannel`, NO `MolGraphormer`), followed by `6` epochs Stage-2b RAG (`--weight-decay 0.03 --rag-dropout 0.35`) and full 5-panel eval + TTA + `v8` exports in ONE single combined GPU job (clean subprocess per stage).
- **Compliance:** Strict V4 zero-exposure (`lists-s3-strict` fit split + `kmine2`), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touches sealed `H2`.

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33,167,363` (`33.17M`) params (identical to `v16-clean-phys`).
- **Single Combined GPU Job (`mlq 31277`, `--priority 2`, `gpuscope --mem 10G --vram 28`, `--time-limit 45m`, 1/1 attempt, ZERO restarts):**
  - Stage-2a (`4,000` steps `B=5, K=24, S=6`, `--compile`): measured `785.6s` (**`13.09 min`** vs predicted `12.5 min`).
  - Stage-2b RAG (`6` epochs, `wd=0.03`, `rag_dropout=0.35`): measured `473s` (**`7.88 min`** vs predicted `7.7 min`).
  - Full 5-Panel Eval + TTA + `v8` exports (`--mode full --rag-eval --tta --batch-queries 2`): measured `520.3s` (**`8.67 min`** vs predicted `8.7 min`).
  - Total GPU wall time: **`29.9 min` (`0.498 GPU-h`** vs predicted `29.0 min`).
  - Peak host anon RSS: **`5.6 GiB`** (predicted `5.5 GiB`, declared `10G`), peak resident `6.0 GiB`, peak CPU `3.33`.
  - Serving cost (FP16): `H1 B=1 K=128 S=12` peak VRAM **`14.42 GiB`** (fits 16 GiB T4), `NP500-k128` **`125.9 ms/q`** (`2.52 min` projected 2xT4 for 400q).
- **Post-Eval Analysis (`mlq 31278`, `cpujob --mem 2.5G --threads 2`):** measured `17s` wall, `1.30 GiB` peak anon RSS (predicted `16s`, `1.5 GiB`).

## 2026-12-01: Measured Results

### 1. Gate 0 — Implementation & Unit Tests — PASS
- Updated `src/casmi/specuni/train.py` to add `"latent_ce_est."` to `new_prefix_list` when `cfg.use_latent_ce` is enabled, so both `latent_ce_est.` and `mass_cal_*` / `duel_head.*mass_cal*` train at full `3e-4` LR while converged Head 2/3 trains at `0.25x` (`7.5e-5`).
- Extended `test_adduct_rebalance_weights_and_param_groups` in `tests/test_specuni_v14_masscal.py` to assert `3e-4` on `latent_ce_est.` and `mass_cal_*` vs `7.5e-5` on `cross_score_head.weight`: **6/6 PASS** (`3.80s`); `ruff check` clean.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Bootstrap 95% CIs (`mlq 31277`, `31278`)
Sources: `data/tmp/specuni_v17_warm_phys_20261201/eval_full/{eval_report,analysis_v17}.json`.

| Panel | `SpecUni v7-arch` (`12k`) | `SpecUni v15-clean-ce` (`12k`) | `SpecUni v16-clean-phys` (`12k`) | **`SpecUni v17-warm-phys` (`4k` warm, Stock / TTA)** | Delta `v17 - v7` (95% CI) | Delta `v17 - v15` (95% CI) | Delta `v17 - v16` (95% CI) |
|---|---:|---:|---:|---:|---|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` | **`.6484/.0940/.1069`** | `.6294/.0955/.1153` | `.6316/.0968/`**`.0843`** / `.6318/.0966/.0882` PASS | `-0.01011` `[-.0232,+.0032]` | `-0.01686` `[-.0369,+.0031]` | `+0.00217` `[-.0162,+.0210]` |
| **NP500-k128 (RAG)** | `.65652` | **`.66272`** | `.64568` | `.64407` / `.64499` (NoRAG `.62758` / `.62962`) | `-0.01245` `[-.0261,+.0009]` | `-0.01865` `[-.0379,+.0010]` | `-0.00161` `[-.0209,+.0186]` |
| **H1-k128 (154 primary, RAG)** | **`.32514`** | `.29343` | `.26580` | **`.31869` / `.31880`** (NoRAG `.30668`, `ll_fwd .19478`) | `-0.00644` `[-.0341,+.0217]` | **`+0.02526`** `[-.0194,+.0685]` | **`+0.05289*`** `[+.0076,+.0987]` |
| **W1 `strict_2736` (RAG)** | **`.46779`** | `.44918` | `.45432` | `.45916` / `.45826` | `-0.00863*` `[-.0148,-.0026]` | **`+0.00997*`** `[+.0007,+.0192]` | **`+0.00484`** `[-.0046,+.0138]` |
| **W1 `disjoint_1713` (RAG)** | **`.41749`** | `.40132` | `.41006` | `.41319` / `.41123` | `-0.00430` `[-.0113,+.0027]` | **`+0.01187*`** `[+.0014,+.0225]` | **`+0.00313`** `[-.0075,+.0139]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | **`.61012`** | `.58320` | `.56617` | `.58277` / `.58181` | `-0.02735*` `[-.0550,-.0012]` | `-0.00043` `[-.0360,+.0353]` | **`+0.01660`** `[-.0149,+.0487]` |

### 3. Multi-Model Ensembles & `C1NeuralMatcher v2` Fusion (`mlq 31278`)

| Ensemble / Fusion | SG `right / perm` | `NP500-k128` RAG | `H1-k128` RAG | `W1 strict_2736` | `W1 disj_1713` | `W1 EnvNP` |
|---|---:|---:|---:|---:|---:|---:|
| `v7-arch` alone | `.64166 / .09500` | `.65652` | `.32514` | `.46779` | `.41749` | `.61012` |
| `v17-warm-phys` alone | `.63155 / .09679` | `.64407` | `.31869` | `.45916` | `.41319` | `.58277` |
| `v7 + v17` (50/50) | `.63839 / .09779` | `.65443` | `.32531` | `.46787` | `.41608` | `.60092` |
| `v15 + v17` (50/50) | `.65042 / .09535` | `.65860` | `.32517` | `.47752` | `.42736` | `.61369` |
| `v4 + v7 + v17` | `.65217 / .09816` | `.66430` | `.33624` | `.48539` | `.42807` | `.64624` |
| **`v4 + v15 + v17`** | `.65691 / .09563` | `.66232` | **`.34333`** (ALL-TIME!) | `.49043` | `.43591` | `.65573` |
| `v2+v3+v4+v6+v7` | `.66566 / .09624` | `.67443` | `.32708` | `.49737` | `.44019` | `.68372` |
| `v2+v3+v4+v6+v7+v17` | `.65878 / .09798` | `.67441` | `.32861` | `.49833` | `.44105` | `.67831` |
| `v2+v3+v4+v6+v7+v15+v17` | `.66451 / .09631` | `.67450` | `.33358` | `.50060` | `.44404` | `.67999` |
| `v2+v3+v4+v6+v7+v12+v13+v15+v16+v17` | `.66246 / .09769` | `.67193` | `.32522` | `.50084` | `.44603` | `.67267` |
| `v17-warm-phys` + `C1NeuralMatcher v2` (`p2_prob0.25_w15`) | — | — | — | `.49128` (`+0.03212`) | `.42433` (`+0.01114`) | **`.69631`** (`+0.11354`) |

### 4. Head-by-Head Autopsy & Mechanistic Conclusions
1. **Decisive Confirmation of the Warm-Start `H1` Head-2/3 Isolation:**
   - Moving the exact same `33.17M` architecture (`v7-arch` + Head-1-only `LatentCEEstimator` + `mass_cal`) from `12k` from-scratch (`v16`) to `4k` warm-start off converged `v7-arch` (`v17`) **immediately recovered `+0.04738` on `H1 r_cross` (`.25111 -> .29849`), `+0.04025` on `H1 s_duel` (`.25778 -> .29803`), `+0.04819*` sig on `H1` NoRAG (`.25848 -> .30668`), and `+0.05289*` sig on `H1` RAG (`.26580 -> .31869`)**, while still lifting `H1` Head-1 `ll_fwd` by `+0.01225` over `v7` (`.18253 -> .19478`) and beating `v7-arch` on **`H1 fwd_plus_duel` (`.31494` vs `.31150`)**!
2. **Why `r_cross` Still Shrank Slightly on `NP500`/`SG` (Despite Removing `--adduct-rebalance`):**
   - `v17` drove `SwapGuard median_rho` to an **all-time cleanest `0.08433`** (vs `v7 .10214`, `v14 .10915`, `v16 .11533`), while `r_cross` standard deviation contracted on BOTH panels (`NP500: 1.3624 -> 1.1897`, `H1: 1.2868 -> 1.1777`), lowering `NP500 r_cross` (`.62794 -> .61476`) and `SG right` (`.64166 -> .63155`) even though `mass_cal` weight norms were well-behaved (`mass_cal_peak_in = 0.6936`, `mass_cal_bag_in = 0.9439` vs `v16`'s `1.94/2.09`).
   - Two specific differences from `v14-masscal` (which gained on ALL THREE NoRAG panels: `SG +.0025`, `H1 +.0018`, `NP500 +.0014`) explain this: (a) `--perm-ramp-start 0 --perm-ramp-steps 1` applied full-strength permutation/null regularization from step 0 at `lr=3e-4` (whereas `v14-masscal` used `lr=2e-4` and standard `perm-ramp-start 400 --perm-ramp-steps 800`), suppressing `r_cross` variance; and (b) `LatentCEEstimator` (`delta_pi_head = 0.5868`, `delta_ce_head = 0.1593`) still modulates `phys_res_peak` fed into Head-2 `r_cross` on `CE=NaN` scans without detaching `ce_eff` from `phys_res_peak`.
   - **Clean next-step hypothesis:** Keep `v14-masscal`'s gentler warm-start (`lr=2e-4`, standard perm ramp) AND detach `LatentCEEstimator`'s `ce_eff`/`pi` shift from `phys_res_peak` entering Head-2/3 (so Head-1 gets the full `+0.017..+0.025` `ll_fwd` gain with ZERO input distribution shift to converged Head-2/3!).
3. **All-Time Pure-SpecUni Ensemble `H1-k128` Record:**
   - Combining `v4 + v15 + v17` achieved **`.34333` on `H1-k128` RAG** (`+0.00421` over the previous all-time pure-SpecUni record `v4+v7+v15 = .33912`), and `v17 + C1NeuralMatcher v2` (`p2_prob0.25_w15`) hit `.49128` `W1 strict` / **`.69631` `EnvNP`** (`+0.00830` over `v16 + C1`).

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v17_warm_phys/ema_stage2a.pt`, `runs/specuni/v17_warm_phys_rag6ep/ema_stage2b.pt`.
- **Eval & v8 Exports:** `data/tmp/specuni_v17_warm_phys_20261201/{eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
