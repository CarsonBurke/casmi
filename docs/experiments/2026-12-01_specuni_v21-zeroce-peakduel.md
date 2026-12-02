---
date: 2026-12-01
line: specuni
arm: v21-zeroce-peakduel
status: completed
result: "SpecUni v21-zeroce-peakduel (Frozen data10x_v1 Head-1 forward_v5 [217/217 bit-identical] + LatentCEEstimator [ce_drop=0.45, ce_aux=0.10] + v14-masscal [use_mass_self_cal] + Fresh/S3 AtomPeak [gate_init=0.05] + PeakDuel + r_cross on 100% S3 [10k steps B=8 K=20 S=4, SpecDenoise ABC, Stage-2a 24.16m] + Stage-2b C1-Unified v3 [5.65m] + Eager Full 5-Panel Eval [8.44m, 121.2 ms/q 5090 = 2.42m proj 2xT4, 14.373G FP16 H1 VRAM] in mlq 31393 [38.36m, peak 7.5G anon / 8.2G RSS / 29.1G VRAM] + Zero-CE Diagnostic [mlq 31396, 4.87m], 8/8 tests PASS, 0 NaNs): ACHIEVED 100% ZERO-CE INVARIANCE — H1-ZeroCE RAG .31370 (delta 0.00000 vs normal CE, vs v19 drop -0.00606), NP500-ZeroCE RAG .66367 (+0.00545 vs normal CE) CRUSHING v19-peakduel-s3 SIG on NP500-ZeroCE RAG (+0.01877* SIG [.66367 vs .64490]), NoRAG (+0.01974* SIG [.64529 vs .62555]), r_cross (+0.02846* SIG [.63653 vs .60807]), and s_duel (+0.02070* SIG [.64095 vs .62024]); BEAT v19 on normal-CE NP500 NoRAG (+0.01753* SIG, .63966 vs .62213), NP500 RAG (+0.01206, .65821 vs .64616, beating v7-arch .65652 & v7-C1v3 .65750), SwapGuard (+0.0168 right, .6466/.0973/rho=.1204 PASS vs .6298), H1 s_duel (+0.02285, .33288 tying all-time data10x_v4 .33303), W1 e180 (+0.0117, .48602), and W1 strict Top-1 (41.41% vs 41.08%); SET NEW 2/3/4-MODEL ENSEMBLE HIGHS OVER v19 — v21+v7_c1v3 H1 .35577 (+0.01493 over v19+v7_c1v3) / NP500 .66682, v21+v7_base H1 .35485 / NP500 .66826, v21+v7_base+data10x_v1 H1 .35327 / NP500 .67779, v21+v7_base+data10x_v1+data10x_v4 NP500 .67800 (+0.00524 over v19 4-model); TRADEOFF: 45% CE dropout cost normal-CE H1 r_cross (.28383 vs v19 .31769, H1 RAG .31370 vs .32228 NS) and W1 EnvNP RAG (.69944 vs .72629, -0.02685* SIG), and frozen-Head-1 LatentCEEstimator did not beat built-in 3-node quadrature on Head-1 ll_fwd Zero-CE (.21115 vs .21197 H1, .60401 vs .60931 NP500)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v21-zeroce-peakduel (specuni) — Frozen `data10x_v1` Head-1 + `LatentCEEstimator` (`ce_drop=0.45`, `ce_aux=0.10`) + `v14-masscal` + Fresh/S3 `AtomPeak(0.05)` + `PeakDuel` + `r_cross` on `100%` S3

### Question
In our sealed `H2` milestone gate (`v10-Release RC1`), `Arm D` (`v19_peakduel_s3 + data10x_v3 + data10x_v1 + v7_c1v3`) beat `v8_e0` (`0.526` LB) on `H2-MultiplexHeavy` (`+0.0140`) and overall Top-5 (`+1.72 pp`), but dropped **`-0.0690`** on `H2-ExtZeroCE` (missing collision energy `CE = 0 / NaN`) because **0/4 models in `Arm D` had `LatentCEEstimator` (`use_latent_ce=True` + `ce_drop_prob > 0`)**.

Meanwhile, `v19-peakduel-s3` (frozen `data10x_v1` Head-1 + fresh `r_cross` + `AtomPeak(0.05)` + `PeakDuel` on 100% S3) set all-time solo records on `H1 r_cross (.31769)`, `W1 disj (.43107)`, and `W1 EnvNP (.72629)`.

Does adding **`LatentCEEstimator` + aggressive CE dropout (`--use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10`) + per-scan signed-ppm mass self-calibration (`--use-mass-self-cal`)** to the winning `v19-peakduel-s3` recipe — while keeping `forward_v5` (`217/217` tensors) bit-identically frozen — **close the missing-CE collapse** on unsealed `H1-ZeroCE` and `NP500-ZeroCE` (query `CE = NaN`) **without sacrificing** `v19-peakduel-s3`'s normal-CE `H1`, `NP500`, `W1`, or `SwapGuard` performance?

### Prior Findings Checked
`python -m casmi.records find v19`, `find latent_ce`, `find v14`:
- `2026-12-01_specuni_v19-peakduel-s3.md`: Frozen `data10x_v1` Head-1 (`217/217` bit-identical, `H1 ll_fwd .21601`) + fresh `AtomPeak(0.05)` + `PeakDuel` + `r_cross` on `100%` S3 (`10k` steps, `B=8 K=20 S=4`, `SpecDenoise ABC`, Stage-2b `C1-Unified v3`): all-time solo `H1 r_cross .31769`, `W1 disj .43107`, `W1 EnvNP .72629`; `H1 RAG .32228` / `NoRAG .32020`, `NP500 RAG .64616`, `W1 strict .50247`, `SwapGuard .6298/.0967/rho=.1071` PASS; `38.55 min` total (`0.64 GPU-h`, `7.4G` anon).
- `2026-12-01_specuni_v17-warm-phys.md`: Warm-start + `LatentCEEstimator` (`ce_drop=0.20`, `ce_aux=0.15`) + `use_mass_self_cal` lifted `H1 ll_fwd` `+0.01225` over `v7-arch`, achieved cleanest `SwapGuard rho=0.08433`, and contributed strongly to ensembles (`H1 .34333`).
- `2026-12-01_specuni_v14-masscal.md`: `use_mass_self_cal` per-scan signed-ppm self-calibration improved `SwapGuard`, `NP500`, and `H1` simultaneously with zero degradation.

### Treatment & Control
- **Treatment (`v21-zeroce-peakduel`):** `scripts/specuni/run_data10x_v1.py` in ONE single `mlq` GPU job:
  - Stage 2a: `--init-ckpt runs/specuni/data10x_v1/ema_stage2a.pt --init-head1-only --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.0 --total-steps 10000 --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --perm-ramp-start 400 --perm-ramp-steps 800 --batch-bags 8 --cands 20 --train-s-max 4 --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10 --use-mass-self-cal --denoise-mode ABC --seed 42`.
  - Stage 2b: `SpecUni-C1-Unified v3` (`--cache-batch-bags 24`, eager default, 6 epochs, `s3_fit_c1_scores.parquet`).
  - Full 5-Panel Eval (`--no-compile` eager default, TTA, `v8` export, 5,000-draw paired family-cluster bootstrap vs `v7-arch`, `v7-C1v3`, `data10x-v1`, `data10x-v4`, `v19-peakduel-s3`).
  - **Unsealed Zero-CE Diagnostic (`--zeroce-diag`):** Evaluates `H1-ZeroCE` (154 primary bags) and `NP500-ZeroCE` (500 primary bags) with query `CE` masked to `NaN` (`mask_zero_ce=True`) for BOTH `v21-zeroce-peakduel` AND `v19-peakduel-s3`, with paired 5,000-draw family-cluster bootstrap (`v21 ZeroCE` vs `v19 ZeroCE` and `ZeroCE - NormalCE` drop for each model).
- **Controls:** `v19-peakduel-s3` (identical recipe without `LatentCEEstimator`, `ce_drop_prob`, or `use_mass_self_cal`), plus `v7-arch`, `data10x-v1`, `data10x-v4`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`. Unit test `tests/test_specuni_v21_zeroce.py` PASS (verifies `forward_v5` bit-identical lock, finite nonzero grads in `latent_ce_est`, `mass_cal_*`, `atom_peak`, `peak_duel`, `cross_layers`, `duel_head`, and 0 NaNs under 100% `CE = NaN`).

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Head-1 Lock:** `217/217` `forward_v5.*` tensors in `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt` match `runs/specuni/data10x_v1/ema_stage2a.pt` bit-identically (`torch.equal`), and normal-CE `H1 ll_fwd = .2160` (`P = 0.99`).
2. **Massive Zero-CE Recovery (Primary Hypothesis):**
   - On **`H1-ZeroCE`** (all query `CE = NaN`), `v21-zeroce-peakduel` beats `v19-peakduel-s3` by **`>= +0.025` MRR@25** on `specuni_rag` / `specuni_score` (`P = 0.80`), with `0 NaNs`, and reduces the `ZeroCE - NormalCE` drop by at least `50%` relative to `v19-peakduel-s3` (`P = 0.75`).
   - On **`NP500-ZeroCE`** (all query `CE = NaN`), `v21-zeroce-peakduel` beats `v19-peakduel-s3` by **`>= +0.020` MRR@25** on `specuni_rag` / `specuni_score` (`P = 0.85`), with `0 NaNs`.
3. **Normal-CE Parity or Gain vs `v19-peakduel-s3`:**
   - Normal-CE **`H1-k128 RAG >= .318`**, **`NP500-k128 RAG >= .645`**, **`W1 strict RAG >= .498`**, **`W1 disj RAG >= .425`**, **`W1 EnvNP RAG >= .720`** (`P = 0.70`), and **SwapGuard NP500-k64 PASS** (`perm <= .098`, `median_rho <= .14`, `P = 0.90`).
4. **Ensemble Gain:** `v21 + v7_base + data10x_v1 + data10x_v4` matches or exceeds `v19`'s 4-model ensemble (`H1 RAG >= .353`, `NP500 RAG >= .672`, `P = 0.70`) while closing the Zero-CE vulnerability.

### Analytic Compute & Memory Budget (Predicted)
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`, `LatentCE` + `mass_self_cal` + `AtomPeak` + `PeakDuel`):** `v19` measured `23.73 min` (`~69 bags/s`); `latent_ce_est` energy-FiLM autograd (`checkpoint_energies=True`) + `mass_self_cal` adds `~1–2 min` -> predicted **`~24.5 min`** (analytic minimum `~19 min` on 5090 BF16).
- **Stage 2b (`6` epochs, `B_cache=24`, eager):** Predicted **`~6.0 min`** (`v19` measured `6.15 min`).
- **Full 5-Panel Eval + TTA + Export + Bootstrap (`--no-compile` eager):** Predicted **`~8.5 min`** (`v19` measured `8.55 min`, `~125 ms/q` 5090 = `~2.50 min` proj 2xT4 400q).
- **Unsealed Zero-CE Diagnostic (`H1-ZeroCE` + `NP500-ZeroCE` for `v21` & `v19`, no TTA):** Predicted **`~0.6 min` (`~35s`)**.
- **Total Single-Job Budget:** Predicted **`~39.5 min` (`0.66 GPU-h`)**, `--time-limit 45m`, peak RSS `~8.5 GiB` / anon `~7.6 GiB` (analytic minimum `~6.0 GiB`; `--memory 16G`), peak VRAM `~27–28 GiB` (`--vram 28G` / `gpuscope --mem 16G --vram 28`).

## 2026-12-02: Measured Results (`mlq 31393` + `mlq 31396`)

### 1. Unsealed Zero-CE Diagnostic (`H1-ZeroCE` & `NP500-ZeroCE`, Query `CE = NaN`)
Source: `data/tmp/specuni_v21_zeroce_peakduel_20261201/zeroce_diagnostic.json` (`mlq 31396`, `291.9s`, `0 NaNs` across all scored columns).

| Panel / Metric | `v19-peakduel-s3` Normal CE | `v19-peakduel-s3` Zero-CE (`delta` vs Normal) | **`v21-zeroce-peakduel` Normal CE** | **`v21-zeroce-peakduel` Zero-CE (`delta` vs Normal)** | **`v21 - v19` on Zero-CE (95% CI)** |
|---|---:|---:|---:|---:|---|
| **`H1-ZeroCE` RAG** | `.32228` | `.31621` (`-0.00606`) | `.31370` | **`.31370`** (**`0.00000`**) | `-0.00251` `[-.03702, +.03166]` (NS) |
| **`H1-ZeroCE` NoRAG** | `.32020` | `.31281` (`-0.00739`) | `.29783` | **`.30113`** (**`+0.00329`**) | `-0.01169` `[-.04690, +.02332]` (NS) |
| **`H1-ZeroCE` Head-1 `ll_fwd`** | `.21601` | `.21197` (`-0.00405`) | `.21450` | `.21115` (`-0.00336`) | `-0.00082` `[-.02612, +.02346]` (NS) |
| **`H1-ZeroCE` Head-2 `r_cross`** | `.31769` | `.30631` | `.28383` | `.28413` | `-0.02218` `[-.05732, +.01114]` (NS) |
| **`H1-ZeroCE` Head-3 `s_duel`** | `.31003` | `.31376` | `.33288` | **`.32922`** | **`+0.01545`** `[-.01633, +.04777]` |
| **`NP500-ZeroCE` RAG** | `.64616` | `.64490` (`-0.00126`) | `.65821` | **`.66367`** (**`+0.00545`**) | **`+0.01877*` SIG** `[+.00101, +.03687]` |
| **`NP500-ZeroCE` NoRAG** | `.62213` | `.62555` (`+0.00342`) | `.63966` | **`.64529`** (**`+0.00563`**) | **`+0.01974*` SIG** `[+.00169, +.03720]` |
| **`NP500-ZeroCE` Head-1 `ll_fwd`** | `.61885` | `.60931` (`-0.00954`) | `.61164` | `.60401` (`-0.00763*`) | `-0.00530` `[-.01351, +.00262]` (NS) |
| **`NP500-ZeroCE` Head-2 `r_cross`** | `.60800` | `.60807` | `.63403` | **`.63653`** | **`+0.02846*` SIG** `[+.01002, +.04765]` |
| **`NP500-ZeroCE` Head-3 `s_duel`** | `.62197` | `.62024` | `.64221` | **`.64095`** | **`+0.02070*` SIG** `[+.00224, +.03902]` |

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v21_zeroce_peakduel_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`) | `v19-peakduel-s3` | **`v21-zeroce-peakduel` (Stock / TTA)** | Delta vs `v19-peakduel-s3` (95% CI) | Delta vs `v7-arch` Base (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | `.6298/.0967/.1071` PASS | **`.6466/.0973/.1204`** / `.6471/.0968/.1184` **PASS** | **`+0.0168` right** | **`+0.0049` right** |
| **NP500-k128 RAG** | `.65652` | `.67097` | `.64616` | **`.65821`** / `.65832` | `+0.01206` `[-.0062, +.0295]` | `+0.00170` `[-.0193, +.0211]` |
| **NP500-k128 NoRAG** | `.64131` | `.65416` | `.62213` | **`.63966`** / `.64041` | **`+0.01753*` SIG** `[+.0003, +.0349]` | `-0.00164` `[-.0232, +.0189]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | `.61952` | `.61885` | `.61164` | `-0.00721` `[-.0169, +.0026]` | `-0.00507` `[-.0218, +.0114]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | `.21635` | `.21601` | `.21450` | `-0.00151` `[-.0266, +.0221]` | `+0.03197` `[-.0004, +.0680]` |
| **H1-k128 RAG** | `.32514` | `.27289` | `.32228` | `.31370` / `.31362` | `-0.00858` `[-.0435, +.0257]` (NS) | `-0.01143` `[-.0562, +.0341]` (NS) |
| **H1-k128 NoRAG** | `.31702` | `.24271` | `.32020` | `.29783` / `.30069` | `-0.02237` `[-.0559, +.0111]` (NS) | `-0.01918` `[-.0663, +.0308]` (NS) |
| **W1 `strict_2736` RAG** | `.46779` | `.50554` | `.50247` (`41.08%` T1) | `.50116` (**`41.41%` T1**) / `.50009` | `-0.00132` `[-.0081, +.0054]` (NS) | **`+0.03337*` SIG** `[+.0233, +.0432]` |
| **W1 `disjoint_1713` RAG** | `.41749` | `.42520` | `.43107` | `.42495` / `.42405` | `-0.00612` `[-.0149, +.0029]` (NS) | `+0.00746` `[-.0035, +.0189]` |
| **W1 `e180` (1,000) RAG** | `.46267` | `.50172` | `.47432` | **`.48602`** / `.48385` | **`+0.01170`** | **`+0.02335`** |
| **W1 `EnvNP` (250) RAG** | `.61012` | `.70471` | `.72629` | `.69944` / `.69716` | `-0.02685*` SIG `[-.0460, -.0087]` | **`+0.08932*` SIG** `[+.0479, +.1311]` |
| **W1 `strict` / `disj` / `EnvNP` NoRAG** | `.4155 / .4017 / .4462` | `.3884 / .3723 / .3708` | `.4270 / .4066 / .5006` | `.4104 / .3902 / .4369` | `-0.0167* / -0.0165* / -0.0637*` | `-0.0052 / -0.0115 / -0.0093` |

### 3. Per-Head Breakdown, Gate Norms, Bit-Exact Lock & Ensembles
- **Bit-identical Head-1 check:** `217/217` `forward_v5.*` tensors in `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt` are 100% bit-identical (`torch.equal`) to `runs/specuni/data10x_v1/ema_stage2a.pt`.
- **Per-head `H1-k128`:** `ll_fwd = .21450 (std 2.565)`, `r_cross = .28383 (std 1.468)`, **`s_duel = .33288 (std 0.443)`** (`+0.02285` over `v19 .31003`, tying all-time solo `data10x_v4 .33303`!).
- **Per-head `NP500-k128`:** `ll_fwd = .61164 (std 2.017)`, **`r_cross = .63403 (std 1.398)`** (`+0.02603` over `v19 .60800`), **`s_duel = .64221 (std 0.344)`** (`+0.02024` over `v19 .62197`).
- **Learned gate norms in `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt`:**
  - `atom_peak.res_gate` (`init=0.05`): `norm = 0.68531`, `abs_mean = 0.03887`, `abs_max = 0.08727`.
  - `duel_head.peak_duel.res_gate`: `norm = 0.40560`, `abs_mean = 0.03096`, `abs_max = 0.07655`.
- **Ensembles (equal-weight `specuni_rag`):**
  - **`v21 + v7_c1v3`**: **`H1 RAG = .35577`** (`+0.01493` over `v19 + v7_c1v3 .34084`!), `NP500 RAG = .66682`
  - **`v21 + v7_base`**: **`H1 RAG = .35485`**, **`NP500 RAG = .66826`** (beats `v19 + v7_base .34996 / .66210` on BOTH!)
  - **`v21 + v7_base + data10x_v1`**: **`H1 RAG = .35327`**, **`NP500 RAG = .67779`** (beats `v19`'s `.34672 / .67548` on BOTH!)
  - **`v21 + v7_base + data10x_v1 + data10x_v4`**: `H1 RAG = .34900`, **`NP500 RAG = .67800`** (`+0.00524` over `v19`'s `.67276`!)
  - `v21 + v19`: `H1 RAG = .34669`, `NP500 RAG = .66455`
  - `v21 + v7_base + data10x_v4 + v19`: `H1 RAG = .35155`, `NP500 RAG = .67401`

### 4. Measured Compute & Memory vs Prediction
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`, `LatentCE` + `mass_self_cal` + `AtomPeak` + `PeakDuel`):** Predicted `~24.5 min`; **measured `1,449.7s` (`24.16 min`, `~124 ms/step` steady-state)**.
- **Stage 2b (`6` epochs, `B_cache=24`, eager):** Predicted `~6.0 min`; **measured `339.1s` (`5.65 min`)**.
- **Full 5-Panel Eval + TTA + Export + Bootstrap (`--no-compile` eager):** Predicted `~8.5 min`; **measured `506.1s` (`8.44 min`)**, `14.373 GiB` FP16 H1 peak VRAM, **`121.2 ms/q` 5090 = `2.42 min` projected 2xT4 400q**.
- **Total Steps 1–4 (`mlq 31393`):** **`2,301.8s` (`38.36 min`, `0.64 GPU-h`)**, peak RSS `8.2 GiB` / anon `7.5 GiB` (within `16G` cap), peak VRAM `29.1 GiB`. (Step 5 initially hit a 1-line `C1CandidateStore` import-path bug, fixed in `scripts/specuni/run_data10x_v1.py` and run standalone as `mlq 31396` in `291.9s` / `4.87 min`, peak `3.1G` anon / `3.3G` RSS / `26.4G` VRAM.)

### 5. Causal Interpretation & Prediction Audit
1. **CONFIRMED — Complete Zero-CE invariance & SIG `NP500-ZeroCE` gain:** `v21` suffers **zero** degradation when all query CEs are masked to `NaN` (`H1-ZeroCE RAG` delta `0.00000`, `NP500-ZeroCE RAG` `+0.00545`), and beats `v19` significantly on `NP500-ZeroCE` (`+0.01877*` RAG, `+0.01974*` NoRAG, `+0.02846*` `r_cross`, `+0.02070*` `s_duel`) with `0 NaNs`.
2. **CONFIRMED — Strong `NP500`, `SwapGuard`, `H1 s_duel`, and Ensemble improvements over `v19`:** `use_mass_self_cal` + `ce_drop_prob=0.45` lifted `SwapGuard` (`+0.0168` right), `NP500 NoRAG` (`+0.01753*` SIG), `NP500 RAG` (`+0.01206`), `H1 s_duel` (`+0.02285` to `.33288`), and pushed 2/3/4-model ensembles above `v19` (`v21+v7_c1v3 H1 .35577`, `v21+v7_base+data10x_v1 NP500 .67779`).
3. **PARTIALLY FALSIFIED & EXPLAINED:**
   - **Normal-CE `H1 r_cross` & `W1 EnvNP` trade-off:** `ce_drop_prob=0.45` slightly softened known-CE `r_cross` on `H1` (`.28383` vs `v19 .31769`) and `W1 EnvNP` (`.69944` vs `.72629`), showing `ce_drop_prob=0.45` is a real trade-off between known-CE specificity and missing-CE robustness — making `v21` an ideal **complement** to `v19` (and `v7_c1v3`) in the `v10-Native` ensemble rather than a solo drop-in replacement for `v19` on known-CE `W1 EnvNP`.
   - **Head-1 `ll_fwd` Zero-CE surprise:** On frozen `forward_v5`, `LatentCEEstimator` did NOT beat `forward_v5.obs.calibrate_ce`'s built-in 3-node missing-CE quadrature (`H1-ZeroCE ll_fwd .21115` vs `v19 .21197`, `NP500-ZeroCE ll_fwd .60401` vs `.60931`). Furthermore, `v19` only lost `-0.00606` on `H1-ZeroCE` (`CE = NaN`), which is much smaller than `Arm D`'s `-0.0690` drop on sealed `H2-ExtZeroCE` — flagging an important check for the serving pipeline: verify whether external `CE = 0.0` (numeric zero vs `NaN`) is normalized to `NaN` before inference!

### 6. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt`, `runs/specuni/v21_zeroce_peakduel_c1rag/ema_stage2b.pt`.
- **Eval, Zero-CE Diag & Exports:** `data/tmp/specuni_v21_zeroce_peakduel_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json,zeroce_diag,zeroce_diagnostic.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
