---
date: 2026-12-02
line: specuni
arm: v22-d10xv3-zeroce
status: completed
result: "NO-GO for v10-RC2: SpecUni v22-d10xv3-ZeroCE-PF2 (Frozen data10x_v3 Head-1 forward_v5 [217/217 bit-identical] + v21 Zero-CE/PeakDuel/AtomPeak/MassCal recipe [10k steps 100% S3, 24.44m] + Stage-2b C1PeakFormer v2 [5.61m] + Full 5-Panel Eval + TTA [8.44m, 120.9 ms/q 5090 = 2.42m proj 2xT4, 14.374G FP16 H1 VRAM] + Zero-CE Diag [2.77m] in mlq 31423 [41.38m total, 0.69 GPU-h, peak 7.6G anon / 8.2G RSS / 29.1G VRAM], 0 NaNs, SwapGuard .64041/.09614/rho=.1374 PASS): achieved near-perfect Zero-CE invariance (H1-ZeroCE .29591 vs normal .29612 [d=-0.00021], NP500-ZeroCE .64082 vs .64361 [d=-0.00279]) and edged v21_pf2 on W1 C1_175 (.64765 vs .63571, +0.01194), W1 truth_IN_ca (.85290 vs .85009), and W1 EnvNP (.70762 vs .70715), AND lifted H1 +0.03175 over data10x_v3 (.29612 vs .26438); HOWEVER trailed v21_pf2 on H1-k128 (.29612 vs .31914, -0.02302), NP500-k128 (.64361 vs .65762, -0.01400), NP500-ZeroCE (.64082 vs .65961, -0.01878* SIG), and W1 strict (.49895 vs .50393), and FAILED the 2-model diversity gate: v21_pf2 + v22_pf2 regressed vs solo v21_pf2 on H1 (.31068 vs .31914, -0.00846), NP500 (.64858 vs .65762, -0.00904), H1-ZeroCE (.31181 vs .31894), and NP500-ZeroCE (.64974 vs .65961), only edging W1 (+0.00199 strict / +0.00711 EnvNP). Root cause: data10x_v3 Head-1 (3k low-LR FT from data10x_v1) sits in the same basin as v21's data10x_v1 Head-1, unlike v7_c1v3 whose distinct backbone lifts v21_pf2+v7_c1v3 to H1 .35749 (+0.03835* SIG) / NP500 .66650."
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-02: v22-d10xv3-zeroce (specuni) — Frozen `data10x_v3` Head-1 + `LatentCEEstimator` (`ce_drop=0.45`, `ce_aux=0.10`) + `v14-masscal` + Fresh/S3 `AtomPeak(0.05)` + `PeakDuel` + `r_cross` on `100%` S3 + Stage-2b `C1PeakFormer v2`

### Question
In our `v10-Native` ensemble, both `v21_zeroce_peakduel_pf2` and `v19_peakduel_s3` freeze `data10x_v1` Head-1 (`forward_v5`). Meanwhile, `data10x_v3` (hard-mined 85% S3 / 15% full-235k V4 curriculum FT from `data10x_v1`) set all-time solo highs on `SwapGuard NP500-k64` (`.6550/.0965/rho=.1196`) and `W1 EnvNP` (`.70708`), with `213/217` `forward_v5.*` float tensors genuinely distinct from `data10x_v1` (`max L2 diff 0.1346`, `mean 0.0122`).

Does training **`SpecUni v22-d10xv3-ZeroCE-PF2`** with `v21`'s exact winning recipe (`--freeze-head1` + fresh S3 Head-2/Head-3 + `AtomPeak(0.05)` + `PeakDuel` + `LatentCEEstimator(ce_drop=0.45, ce_aux=0.10)` + `use_mass_self_cal`, `100%` S3, `10k` steps, `SpecDenoise ABC`, now also benefiting from `main`'s 7-site `CE<=0.0` sentinel fix) initialized from **`data10x_v3/ema_stage2a.pt`**, followed by Stage-2b `C1PeakFormer v2` (reusing V4-clean `data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/`), produce a **genuinely diverse second Zero-CE + PeakDuel + PF2 backbone** that:
1. Matches `v21_zeroce_peakduel_pf2`'s strong standalone performance across `W1`, `NP500-k128`, `H1-k128`, `SwapGuard`, and `Zero-CE` (`H1-ZeroCE`, `NP500-ZeroCE`), AND
2. Delivers a meaningful **2-model diversity gain** in `v21_pf2 + v22_pf2` over `v21_pf2` alone on `H1-k128`, `NP500-k128`, and `NP500-ZeroCE`?

### Prior Findings Checked
`python -m casmi.records find v21`, `find data10x_v3`, `find stage2b-pf2`:
- `2026-12-01_specuni_v21-zeroce-peakduel.md`: Frozen `data10x_v1` Head-1 + `LatentCE(0.45, 0.10)` + `use_mass_self_cal` + `AtomPeak(0.05)` + `PeakDuel` on 100% S3 (`10k` steps, `B=8 K=20 S=4`, `SpecDenoise ABC`) achieved 100% Zero-CE invariance (`H1-ZeroCE .31370`, `NP500-ZeroCE .66367 [+0.01877* SIG vs v19]`), `SwapGuard .6466/.0973/rho=.1204 PASS`, `NP500 RAG .65821`, `H1 s_duel .33288`.
- `2026-12-02_specuni_stage2b-pf2-v1.md`: 7-site `CE<=0.0` sentinel fix (`torch.isfinite(ce) & (ce > 0.0)`) verified bit-exact `CE=0.0/-5.0 == CE=NaN`; Stage-2b `C1PeakFormer v2` lifted `v21_pf2` across W1 & H1 (`H1 RAG .31914`, `W1 strict .50393 [41.74% T1]`, `W1 disj .42836`, `W1 EnvNP .70715`, `W1 C1_175 .63571`, `W1 truth_IN_ca .85009 [78.47% T1]`, `NP500 RAG .65762`, `SwapGuard .64643/.09819/rho=.12469 PASS`).
- `2026-12-01_specuni_data10x-v3.md`: `data10x_v3` achieved all-time solo `SwapGuard .6550/.0965/rho=.1196` and `W1 EnvNP .70708`, `NP500 RAG .66806`, `W1 strict .49875`, `W1 strict ll_fwd .31364 (+0.00872* SIG)`, `H1 ll_fwd .20336` (slightly below `data10x_v1 .21635` due to 85% S3 FT on Head-1).

### Treatment & Control
- **Treatment (`v22-d10xv3-zeroce-pf2`):** `scripts/specuni/run_data10x_v1.py` in ONE single `mlq` GPU job:
  - Stage-2a: `--init-ckpt runs/specuni/data10x_v3/ema_stage2a.pt --init-head1-only --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.0 --total-steps 10000 --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --perm-ramp-start 400 --perm-ramp-steps 800 --batch-bags 8 --cands 20 --train-s-max 4 --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10 --use-mass-self-cal --denoise-mode ABC --seed 42` -> `runs/specuni/v22_d10xv3_zeroce/ema_stage2a.pt`.
  - Stage-2b (`C1PeakFormer v2`): reusing V4-clean `data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/s3_fit_c1_scores.parquet` (`--cache-batch-bags 24`, 6 epochs, eager, exact `run_stage2b_pf2.py` hyperparams) -> `runs/specuni/v22_d10xv3_zeroce_pf2/ema_stage2b.pt`.
  - Full 5-Panel Eval (`--no-compile` eager, `--rag-eval`, `--tta`, `--c1-cache-dir data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache`).
  - Unsealed Zero-CE Diagnostic (`--zeroce-diag`, `H1-ZeroCE` & `NP500-ZeroCE` with `mask_zero_ce=True`, directly vs `v21_zeroce_peakduel_pf2`).
  - Post-eval CPU analysis: W1 full slice comparison (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `C2_1420`, `C3_1141`, `truth_IN_ca`, `e180`), paired bootstrap vs `v21_zeroce_peakduel_pf2` and `data10x_v3`, 2-model blend `v21_pf2 + v22_pf2` (and 3-model `v21_pf2 + v22_pf2 + data10x_v1_pf2`) on `H1`, `NP500`, `W1`, and `Zero-CE`, plus bit-exact `217/217` Head-1 lock check.
- **Controls:** `v21_zeroce_peakduel_pf2` (frozen `data10x_v1` Head-1, identical recipe + PF2) and `data10x_v3` (unfrozen `data10x_v3` baseline).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`. Existing `tests/test_specuni_v21_zeroce.py` 3/3 PASS.

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Head-1 Lock:** `217/217` `forward_v5.*` tensors in `runs/specuni/v22_d10xv3_zeroce/ema_stage2a.pt` match `runs/specuni/data10x_v3/ema_stage2a.pt` bit-identically (`torch.equal`, `P = 0.99`), with `W1 strict ll_fwd ~ .313` and `H1 ll_fwd ~ .203`.
2. **Standalone Parity with `v21_pf2` & Massive Lift over `data10x_v3` on `H1`:**
   - `H1-k128 RAG >= .308` (`+0.044+` over `data10x_v3 .26438`, within `~0.01` of `v21_pf2 .31914` given `data10x_v3`'s `-0.013` lower `H1 ll_fwd`, `P = 0.75`).
   - `NP500-k128 RAG >= .655`, `W1 strict_2736 RAG >= .500`, `W1 EnvNP RAG >= .705`, `SwapGuard NP500-k64 PASS` (`right >= .645`, `perm <= .099`, `rho <= .14`, `P = 0.80`).
3. **Zero-CE Invariance:** `0 NaNs`, `|H1-ZeroCE - H1-Normal| <= 0.008`, `NP500-ZeroCE RAG >= .655` (`P = 0.85`).
4. **Genuine 2-Model Diversity Gain (`v21_pf2 + v22_pf2`):** Equal-weight blend `v21_pf2 + v22_pf2` beats solo `v21_pf2` by **`>= +0.006` MRR@25 on `H1-k128 RAG`** (`>= .325`) AND **`>= +0.004` MRR@25 on `NP500-k128 RAG`** (`>= .662`, `P = 0.70`), justifying GO for `v10-RC2`.

### Analytic Compute & Memory Budget (Predicted)
- **Stage-2a (`10,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`, `torch.compile`):** `v21` measured `24.16 min` (`~124 ms/step`, analytic min `~19 min`).
- **Stage-2b (`C1PeakFormer v2`, 6 epochs, `B_cache=24`, eager, cached C1):** `v21` measured `5.65 min`.
- **Full 5-Panel Eval + TTA + Export + Bootstrap (`--no-compile` eager):** `v21` measured `8.44 min`.
- **Unsealed Zero-CE Diagnostic (`H1-ZeroCE` + `NP500-ZeroCE` for `v22_pf2` & `v21_pf2`):** `v21` measured `4.87 min` (`291.9s`).
- **Total Single-Job Budget:** Predicted **`~43.1 min` (`0.72 GPU-h`)**, `--time-limit 55m`, `--cpus 4`, `--memory 16G` (predicted peak `~7.5 GiB` anon / `~8.2 GiB` RSS, analytic min `~6.0 GiB`), `--vram 29G` / `gpuscope --mem 16G --vram 29` (measured `29.1 GiB` peak in `mlq 31393`).

## 2026-12-02: Measured Results (`mlq 31423`) — **NO-GO for `v10-RC2`**

### 1. Standalone 5-Panel & Zero-CE Results (`v22_d10xv3_zeroce_pf2` vs `v21_zeroce_peakduel_pf2` & `data10x_v3`)
Sources: `data/tmp/specuni_v22_d10xv3_zeroce_20261202/{eval_full/eval_report.json,bootstrap_comparison.json,zeroce_diagnostic.json,diversity_and_pf2_analysis.json}`.

| Panel / Metric | `data10x_v3` (`c1rag`) | `v21_zeroce_peakduel_pf2` | **`v22_d10xv3_zeroce_pf2` (Stock / TTA)** | Delta vs `v21_pf2` (95% CI) | Delta vs `data10x_v3` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6550/.0965/.1196` PASS | `.6464/.0982/.1247` PASS | **`.64041/.09614/.1374`** / `.64019/.09602/.13045` **PASS** | `-0.0060` right, PASS | `-0.0146` right, PASS |
| **NP500-k128 RAG** | **`.66806`** | `.65762` | `.64361` / `.64471` | `-0.01400` `[-.0305, +.0023]` | **`-0.02445*` SIG** `[-.0423, -.0068]` |
| **NP500-k128 NoRAG** | **`.64679`** | `.63962` | `.63604` / `.63479` | `-0.00358` `[-.0194, +.0126]` | `-0.01075` `[-.0281, +.0066]` |
| **NP500-ZeroCE RAG** (`CE = NaN/0.0`) | — | **`.65961`** (`+0.00199`) | `.64082` (`-0.00279` vs norm, `0 NaN`) | **`-0.01878*` SIG** `[-.0354, -.0029]` | — |
| **H1-k128 RAG** | `.26438` | **`.31914`** | `.29612` / `.29779` | `-0.02302` `[-.0468, +.0005]` | `+0.03175` `[-.0011, +.0676]` |
| **H1-k128 NoRAG** | `.24655` | **`.29783`** | `.27621` / `.27477` | `-0.02163` `[-.0502, +.0058]` | `+0.02965` `[-.0093, +.0694]` |
| **H1-ZeroCE RAG** (`CE = NaN/0.0`) | — | **`.31894`** (`-0.00021`) | `.29591` (`-0.00021` vs norm, `0 NaN`) | `-0.02302` `[-.0468, +.0004]` | — |
| **W1 `strict_2736` RAG** | `.49875` (`41.41%` T1) | **`.50393`** (`41.74%` T1) | `.49895` (`41.08%` T1) / `.49601` | `-0.00498` `[-.0114, +.0013]` | `+0.00020` `[-.0080, +.0082]` |
| **W1 `disj_1713` RAG** | `.41991` (`33.68%` T1) | **`.42836`** (`34.44%` T1) | `.42263` (`33.57%` T1) / `.41966` | `-0.00573` `[-.0140, +.0025]` | `+0.00273` `[-.0078, +.0128]` |
| **W1 `EnvNP` (250) RAG** | `.70708` (`62.00%` T1) | `.70715` (`61.20%` T1) | **`.70762`** (`60.00%` T1) / `.70697` | **`+0.00047`** `[-.0183, +.0189]` | **`+0.00054`** `[-.0235, +.0246]` |
| **W1 `C1_175` RAG** | `.61354` (`53.14%` T1) | `.63571` (`53.14%` T1) | **`.64765`** (`54.86%` T1) | **`+0.01194`** `[-.0146, +.0391]` | `+0.03411` `[-.0069, +.0763]` |
| **W1 `truth_IN_ca` RAG** | `.83855` (`78.11%` T1) | `.85009` (`78.47%` T1) | **`.85290`** (`78.29%` T1) | **`+0.00280`** `[-.0083, +.0137]` | `+0.01435` `[-.0031, +.0316]` |
| **W1 `e180` (1,000) RAG** | **`.49978`** (`43.00%` T1) | `.48527` (`41.60%` T1) | `.48040` (`41.00%` T1) | `-0.00487` `[-.0155, +.0055]` | **`-0.01938*` SIG** `[-.0308, -.0076]` |

### 2. Per-Head Breakdown, Bit-Exact Lock & Gate Norms
- **Bit-identical Head-1 check:** `217/217` `forward_v5.*` tensors in `runs/specuni/v22_d10xv3_zeroce/ema_stage2a.pt` are 100% bit-identical (`torch.equal`) to `runs/specuni/data10x_v3/ema_stage2a.pt`.
- **Per-head `H1-k128`:** `ll_fwd = .21395 (std 2.5707)` (virtually tied with `v21_pf2 .21450`), `r_cross = .27680 (std 1.4128)` (vs `v21 .28385`), `s_duel = .29793 (std 0.4490)` (`-0.03491` below `v21 .33284`).
- **Per-head `NP500-k128`:** `ll_fwd = .61299 (std 2.0111)` (`+0.00136` over `v21 .61163`), `r_cross = .61214 (std 1.3881)` (`-0.02571` below `v21 .63785`), `s_duel = .63396 (std 0.3653)` (vs `v21 .64041`).
- **Gate norms:** `atom_peak.res_gate` (`norm=0.62248`, `abs_mean=0.03384`, `abs_max=0.08577`); `duel_head.peak_duel.res_gate` (`norm=0.44037`, `abs_mean=0.03404`, `abs_max=0.08257`).

### 3. Diversity & Ensemble Blend Analysis (vs Solo `v21_pf2`)
| Blend (`specuni_rag` equal-weight) | `H1-k128 RAG` (delta vs `v21_pf2`) | `NP500-k128 RAG` (delta vs `v21_pf2`) | `H1-ZeroCE` / `NP500-ZeroCE` | `W1 strict / disj / EnvNP` |
|---|---:|---:|---|---|
| Solo `v21_pf2` (control) | `.31914` | `.65762` | `.31894` / `.65961` | `.50393 / .42836 / .70715` |
| **`v21_pf2 + v22_pf2`** (raw) | `.31068` (**`-0.00846`**) | `.64858` (**`-0.00904`**) | `.31181` (`-0.0071`) / `.64974` (`-0.0099`) | **`.50592`** (`+.0020`) / **`.43106`** (`+.0027`) / **`.71426`** (`+.0071`) |
| **`v21_pf2 + v22_pf2`** (global_sd) | `.31068` (`-0.00846`) | `.64958` (`-0.00804`) | — | — |
| `v21_pf2 + data10x_v1_pf2` (raw) | `.31106` (`-0.00808`) | **`.66726`** (`+0.00965`) | — | — |
| `v21_pf2 + v22_pf2 + data10x_v1_pf2` | `.31368` (`-0.00546`) | `.65789` (`+0.00027`) | — | — |
| **`v21_pf2 + v7_c1v3`** (raw) | **`.35749`** (**`+0.03835*` SIG**) | **`.66650`** (`+0.00889`) | — | — |
| `v21_pf2 + v22_pf2 + v7_c1v3` (raw) | `.34389` (`+0.02475`, `-0.0136` vs 2-model) | `.66864` (`+0.01102`) | — | — |

### 4. Measured Compute & Memory vs Prediction (`mlq 31423`)
- **Stage-2a (`10k` steps, `B=8 K=20 S=4`, `torch.compile`):** Predicted `~24.5 min`; **measured `1,466.3s` (`24.44 min`)**.
- **Stage-2b (`C1PeakFormer v2`, 6 epochs, `B_cache=24`, eager, cached C1):** Predicted `~5.65 min`; **measured `336.8s` (`5.61 min`)**.
- **Full 5-Panel Eval + TTA + Export + Bootstrap (`--no-compile` eager):** Predicted `~8.44 min`; **measured `506.4s` (`8.44 min`)**, `14.374 GiB` FP16 H1 peak VRAM, **`120.9 ms/q` 5090 = `2.42 min` proj 2xT4 400q**.
- **Unsealed Zero-CE Diagnostic (`v22_pf2` & `v21_pf2`):** Predicted `~4.87 min`; **measured `166.1s` (`2.77 min`)**.
- **Total (`mlq 31423`, exit 0):** **`2,482.5s` (`41.38 min`, `0.69 GPU-h`)** vs predicted `43.1 min`; peak RSS **`8.2 GiB`** / anon **`7.6 GiB`** (within `16G` cap), peak VRAM **`29.1 GiB`**.

### 5. Causal Diagnosis & Decision (**NO-GO for `v10-RC2`**)
1. **Predictions 1 & 3 CONFIRMED:** `217/217` Head-1 weights bit-exact to `data10x_v3`; `0 NaNs` and near-exact Zero-CE invariance (`H1` `-0.00021`, `NP500` `-0.00279`); `SwapGuard PASS` (`.64041/.09614/rho=.1374`).
2. **Predictions 2 & 4 FALSIFIED — Why `v22_pf2` failed to add diversity over `v21_pf2`:**
   - `data10x_v3` was only a 3,000-step low-LR (`5e-5 -> 5e-6`, L2-SP anchored) fine-tune *from* `data10x_v1`. Its `forward_v5` sits in the **same basin** as `v21_pf2`'s `data10x_v1` Head-1 (`H1 ll_fwd .21395` vs `.21450`), so freezing it and running the identical Stage-2a recipe (`seed=42`, `100%` S3, `ce_drop=0.45`) produced a correlated twin that is `-0.014` to `-0.023` weaker on `NP500` (`r_cross .6121` vs `.6379`) and `H1` (`s_duel .2979` vs `.3328`).
   - Consequently, blending `v21_pf2 + v22_pf2` **regressed** vs solo `v21_pf2` on `H1` (`-0.00846`), `NP500` (`-0.00904`), `H1-ZeroCE` (`-0.00712`), and `NP500-ZeroCE` (`-0.00987`), and even diluted `v21_pf2 + v7_c1v3` on `H1` (`.35749 -> .34389`).
   - By contrast, **`v21_pf2 + v7_c1v3`** (genuinely distinct Head-1 trained from scratch on `20k S3`) jumped **`+0.03835*` SIG** on `H1` (`.35749`) and `+0.00889` on `NP500` (`.66650`).
3. **Verdict:** **NO-GO for `v10-RC2`.** Do NOT add `v22_d10xv3_zeroce_pf2` to `v10-RC2`. If a second Zero-CE backbone is needed, initialize from a **genuinely independent Head-1 basin** (e.g., `v7-arch`, or train a fresh Zero-CE `v7-arch` trunk with `C1PeakFormer v2` Stage-2b).

### 6. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v22_d10xv3_zeroce_pf2/ema_stage2b.pt` (and `runs/specuni/v22_d10xv3_zeroce/ema_stage2a.pt`).
- **Retained Reports:** `data/tmp/specuni_v22_d10xv3_zeroce_20261202/{eval_full/eval_report.json,bootstrap_comparison.json,zeroce_diagnostic.json,diversity_and_pf2_analysis.json}` (heavy parquets/exports cleaned).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
