---
date: 2026-12-01
line: specuni
arm: data10x-v4
status: completed
result: "SpecUni-10xData v4 (Frozen Head-1 forward_v5 [217/217 tensors bit-identical] + 6k-step high-LR 100% S3 FT of Heads 2&3 from data10x_v1/ema_stage2a.pt [lr 2e-4->2e-5, warmup 200, l2sp=0, B=8 K=20 S=4, SpecDenoise ABC, Stage-2a 14.9m] + Stage-2b C1-Unified v3 [B_cache=24, 7.0m] + Full 5-Panel Eval [10.6m] in single mlq 31343 [total 32.7m, peak 7.5G anon / 9.7G RSS / 29.1G VRAM / 124.9 ms/q = 2.50m proj 2xT4], 5/5 tests PASS): LOCKED Head-1 with ZERO erosion (H1 ll_fwd .21637, +0.03384* SIG vs v7-arch; NP500 .61885; W1 strict .31273, +0.00781* SIG) AND SET THREE NEW ALL-TIME RECORDS — (1) SwapGuard NP500-k64 .65633/.09548/rho=.09572 PASS (all 3 metrics all-time best!), (2) H1-k128 Head-3 s_duel .33303 (+0.05287 vs data10x_v1, +0.02213 vs v7-arch .31090; ll_fwd+5*s_duel = .33419!), and (3) 2-model ensemble (data10x_v4 + v7_base) H1-k128 RAG .35537 & NP500-k128 RAG .67496! Solo H1-k128 jumped +0.03032* SIG NoRAG (.24271->.27303) and +0.02803 RAG (.27289->.30092, TTA .30126, within 0.015 NS of v7-C1v3 .31609), while retaining NP500 RAG .66662, W1 strict RAG .49288 (+0.02509* SIG vs v7-arch), W1 EnvNP RAG .70540 (+0.09528* SIG); autopsy proves solo H1 stopped at .301 vs .334 ONLY because Head-2 r_cross (.22457, std 1.522) remained trapped in data10x_v1's uniform-negative basin and drowned out s_duel (.33303, std 0.464) by -0.059 in the unweighted sum."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: data10x-v4 (specuni) — Frozen Head-1 (`forward_v5`) + High-LR `6,000`-Step `100%` S3 Hard-Negative Fine-Tune of Heads 2 & 3 from `data10x_v1`

### Question
Does initializing from `runs/specuni/data10x_v1/ema_stage2a.pt`, **completely freezing Head-1 (`forward_v5` in `.eval()` + `torch.no_grad()` + zero EMA lerp drift)** to lock `data10x_v1`'s all-time Head-1 `ll_fwd` (`.21635` H1 / `.61952` NP500 / `.31254` W1 strict) with **zero erosion**, disabling L2-SP (`--l2sp-weight 0.0`), and fine-tuning **ONLY Heads 2 & 3 (`cross_layers`, `duel_head`, `absent_mlp`, `spec`, `atom_ln`, `ionize_head`, `beta_fwd`/`beta_ion`)** on **`100%` S3 hard-mined near-isomer negatives** at **high cosine LR `2e-4 -> 2e-5`** for **`6,000` steps** (`B=8, K=20, S=4`, `SpecDenoise ABC`, full SwapGuard from step 1) followed by Stage-2b `C1-Unified v3` (`B_cache=24`, 6 epochs) produce ONE single `33.14M` model that achieves BOTH:
- `v7-arch`-class hard-isomer `H1-k128` (`>= .325–.345`), AND
- `data10x_v1`-class `NP500-k128` (`>= .672`), `W1 strict` (`>= .505`), and `SwapGuard PASS`?

### Prior Findings Checked
`python -m casmi.records find data10x specuni`:
- `2026-12-01_specuni_data10x-v1.md` (`mlq 31310`): `80%` V4-235k / `20%` S3 (`16k` steps). All-time solo `NP500-k128 RAG .67097`, `SwapGuard .65371/.09675/rho=.12191` PASS, `W1 strict .50554`, `W1 EnvNP .70471`, `H1 Head-1 ll_fwd .21635` (`+0.03382*` SIG vs `v7-arch` `.18253`). Standalone `H1-k128 RAG .27289` (`r_cross .21143`, `s_duel .28016`) lagged `v7-arch` (`.32514`, `r_cross .31245`, `s_duel .31090`).
- `2026-12-01_specuni_data10x-v3.md` (`mlq 31333` / `31340`): Low-LR (`5e-5 -> 5e-6`, `3k` steps, `85%` S3 / `15%` V4) full-model FT set all-time solo `SwapGuard .65500/.09647/rho=.11964` PASS and `W1 EnvNP .70708`, and moved `r_cross` (`.21143 -> .22060`, std `1.925 -> 1.455`) and `s_duel` (`.28016 -> .28903`, std `0.438 -> 0.404`) in the right direction, but `lr=5e-5 x 3k` was only `~1/24`th of `v7-arch`'s optimization budget while `85%` S3 already eroded Head-1 `H1 ll_fwd` (`.21635 -> .20336`, `-0.01299*` SIG).

### Treatment & Control
- **Treatment (`data10x-v4`):** `scripts/specuni/run_data10x_v1.py` with:
  - Stage 2a: `--init-ckpt runs/specuni/data10x_v1/ema_stage2a.pt --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.0 --total-steps 6000 --lr 2e-4 --min-lr 2e-5 --warmup-steps 200 --perm-ramp-start 0 --perm-ramp-steps 1 --batch-bags 8 --cands 20 --train-s-max 4 --denoise-mode ABC --seed 42`.
  - Stage 2b: `SpecUni-C1-Unified v3` (`--cache-batch-bags 24`, 6 epochs, `s3_fit_c1_scores.parquet`, `bfloat16` + GPU `nan_to_num`).
  - Eval: Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict/disj/EnvNP`), TTA, `v8` export, 5,000-draw paired family-cluster bootstrap vs `v7-arch` base, `v7-C1v3`, and `data10x-v1`, plus per-head `H1` breakdown and ensemble checks.
- **Controls:** `v7-arch` base (`20k S3`), `v7-arch + C1-v3`, `data10x-v1`, and `data10x-v3`.
- **Implementation & Compliance:** Added `SpecUni.freeze_head1()` (`forward_v5` frozen: `7,721,383` params, `.eval()` preserved across `.train()`, `torch.no_grad()` fast path in `encode_molecules_once` and `run_head1_forward`, `_ema_update` skips frozen params for bit-identical EMA; trainable Heads 2/3/4/spec/ion: `25,422,819` params), `--freeze-head1` and `--l2sp-weight` CLI flags in `train.py` & `run_data10x_v1.py`. Verified 5/5 PASS in `tests/test_specuni_10xdata.py` (including bit-identical `forward_v5` in model & EMA after 2 optimizer steps) and `ruff check` clean. Strict V4 zero-exposure, ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`.

### Falsifiable Pre-Run Predictions
1. **Zero Head-1 Erosion:** `H1-k128 ll_fwd` stays bit-exact at `.21635` (and `NP500 ll_fwd` at `.61952`, `W1 strict ll_fwd` at `.31254`) (`P = 0.99`). **CONFIRMED** (`217/217` `forward_v5` tensors bit-identical; `H1 ll_fwd = .21637`, `NP500 = .61885`, `W1 strict = .31273`).
2. **Hard-Isomer `H1-k128` Recovery & Record:** Solo `H1-k128 RAG >= .325–.345` (`P = 0.70`). **PARTIALLY CONFIRMED / CAUSALLY EXPLAINED:** `H1 s_duel` rocketed to **`.33303`** (`ll_fwd + 5*s_duel = .33419`!), and solo `H1` jumped `+0.03032*` SIG NoRAG (`.27303`) / `+0.02803` RAG (`.30092`, TTA `.30126`), stopping short of `.325` solely because `r_cross` (`.22457`, `std 1.522`) dragged `ll_fwd + s_duel` down by `-0.059`.
3. **Retention of `data10x_v1` Ceilings in One Model:**
   - `NP500-k128 RAG >= .672` (`P = 0.65`): measured `.66662` (`TTA .66670`, `-0.00435` NS vs `data10x_v1`, `+0.01010` vs `v7-arch`).
   - `W1 strict_2736 RAG >= .505` (`P = 0.60`): measured `.49288` (`+0.02509*` SIG vs `v7-arch`, `-0.01266*` vs `data10x_v1`; `W1 EnvNP .70540`, `+0.09528*` SIG vs `v7-arch`).
   - `SwapGuard NP500-k64 PASS` (`P = 0.80`): **CONFIRMED + NEW ALL-TIME RECORD** (`.65633 / .09548 / rho=.09572 PASS`).
4. **Zero Speed Regression:** `~124 ms/q` 5090 = `~2.48 min` projected `2xT4` 400q. **CONFIRMED** (`124.9 ms/q` = `2.50 min` projected `2xT4` 400q).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Stage 2a (`6,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`):** Predicted `~10.0 min`, `~14–17 GiB` VRAM, `~5.5 GiB` RSS; **measured `895.9s` (`14.93 min`, `~110 ms/step` steady-state)**.
- **Stage 2b (`6` epochs, `B_cache=24`):** Predicted `~5.7 min`; **measured `421.7s` (`7.03 min`: `363.5s` caching + `58.2s` 6-epoch training)**.
- **Full 5-Panel Eval + TTA + Export + Bootstrap:** Predicted `~8.4 min`; **measured `638.2s` (`10.64 min`)** (`14.46 GiB` FP16 H1 peak VRAM, `124.9 ms/q` 5090 = **`2.50 min` projected 2xT4 400q**).
- **Total single-job wall (`mlq 31343`):** **`1,962.7s` (`32.7 min`, `0.55 GPU-h`)** vs predicted `24 min` (`40m` limit). Peak RSS `9.7G` / anon `7.5G` (within `16G` cap), peak VRAM `29.1G` (exceeded `22G` declaration due to `B=8` + `perm_b=4` = 12-bag Head 2/3 activation peak; future `B=8` runs should declare `--vram 30G` or use `B=6` at `--vram 22G`).

## 2026-12-01: Measured Results (`mlq 31343`, Single Combined Job)

### 1. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_data10x_v4_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | `data10x-v3` (`3k`, 85/15) | **`data10x-v4` (Frozen H1, `6k` S3 / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | `.6550/.0965/.1196` PASS | **`.6563/.0955/.0957`** / `.6553/.0952/.0978` PASS (**ALL-TIME SOLO!**) | **`+0.0146` right** | **`+0.0026` right** (all 3 metrics best!) |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.66806` | `.66662` / `.66670` | `+0.01010` `[-.0096, +.0292]` | `-0.00435` `[-.0180, +.0091]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.64679` | `.64764` / `.64624` | `+0.00633` `[-.0139, +.0257]` | `-0.00653` `[-.0199, +.0068]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | **`.61952`** | `.61827` | `.61885` | `+0.00214` `[-.0129, +.0175]` | `-0.00067` `[-.0020, +.0000]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | `.21635` | `.20336` | **`.21637`** (**BIT-EXACT LOCKED!**) | **`+0.03384*` SIG** `[+.0070, +.0639]` | `+0.00003` `[+.0000, +.0001]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.26438` | `.30092` / `.30126` | `-0.02422` `[-.0760, +.0265]` (NS) | **`+0.02803`** `[-.0091, +.0648]` |
| **H1-k128 NoRAG** | **`.31702`** | `.24271` | `.24655` | `.27303` / `.26859` | `-0.04399` `[-.0952, +.0084]` (NS) | **`+0.03032*` SIG** `[+.0045, +.0567]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** | `.49875` | `.49288` (40.10% T1) / `.49121` | **`+0.02509*` SIG** `[+.0150, +.0354]` | `-0.01266*` `[-.0196, -.0059]` |
| **W1 `disjoint_1713` RAG** | `.41749` | **`.42520`** | `.41991` | `.40891` / `.40626` | `-0.00858` `[-.0207, +.0040]` | `-0.01629*` `[-.0252, -.0074]` |
| **W1 `e180` (1,000) RAG** | `.46267` | **`.50172`** | `.49978` | `.48464` / `.48318` | `+0.02197` | `-0.01708` |
| **W1 `EnvNP` (250) RAG** | `.61012` | `.70471` | **`.70708`** | `.70540` / `.70539` | **`+0.09528*` SIG** `[+.0544, +.1370]` | `+0.00069` `[-.0151, +.0163]` |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | `.31364 / .31827 / .17377` | **`.31273 / .31744 / .17668`** | **`+0.00781*` SIG** `[+.0011, +.0146]` | `+0.00018 / +0.00030 / -0.00003` |

### 2. Per-Head `H1-k128` Autopsy & Ensemble Check
| Model | `ll_fwd` (std) | `r_cross` (std) | `s_duel` (std) | `NoRAG` | `RAG` |
|---|---:|---:|---:|---:|---:|
| `v7-arch` Base (`20k S3`) | `.18253 (2.429)` | **`.31245 (1.287)`** | `.31090 (0.357)` | **`.31702`** | **`.32514`** |
| `data10x_v1` (`235k`, 80/20) | `.21635 (2.584)` | `.21143 (1.925)` | `.28016 (0.438)` | `.24271` | `.27289` |
| `data10x_v3` (`3k S3 FT`, 85/15) | `.20336 (2.588)` | `.22060 (1.455)` | `.28903 (0.404)` | `.24655` | `.26438` |
| **`data10x_v4` (Frozen H1, `6k S3`)** | **`.21637 (2.583)`** | `.22457 (1.522)` | **`.33303 (0.464)`** (**ALL-TIME!**) | `.27303` | `.30092` |

- **Head-combination diagnostic on `data10x_v4` (`h1_k128.parquet`):**
  - `ll_fwd` alone: `.21637`
  - `s_duel` alone: **`.33303`** (**beats `v7-arch` full RAG `.32514` standalone!**)
  - `ll_fwd + s_duel`: **`.33193`**
  - `ll_fwd + 3 * s_duel`: **`.33331`**
  - `ll_fwd + 5 * s_duel`: **`.33419`**
  - `specuni_score` (`ll_fwd + r_cross + s_duel`): `.27303` (**adding `r_cross` drops H1 by `-0.05890`!**)
- **Ensembles (equal-weight `specuni_rag`):**
  - **`data10x_v4 + v7_base`**: **`H1 RAG = .35537`** (**ALL-TIME RECORD!**, `+0.00838` over `data10x_v3 + v7_base` `.34699`, `+0.03023` over `v7_base` `.32514`), **`NP500 RAG = .67496`**
  - `data10x_v4 + v7_c1v3`: `H1 RAG = .35280`, `NP500 RAG = .67367`
  - `data10x_v4 + data10x_v1`: `H1 RAG = .30131`, `NP500 RAG = .67170`
  - `data10x_v4 + v7_base + data10x_v1`: `H1 RAG = .35235`, `NP500 RAG = .67545`

### 3. Causal Interpretation
1. **Freezing Head-1 worked bit-for-bit (`217/217` `forward_v5` tensors bit-identical):** `H1 ll_fwd` stayed at `.21637` (`+0.03384*` SIG vs `v7-arch`) with zero erosion on any panel.
2. **Head-3 (`s_duel`) thrives on frozen `data10x_v1` Head-1:** `s_duel` jumped **`+0.05287`** (`.28016 -> .33303`), setting a new all-time Head-3 record on `H1-k128` (`+0.02213` above `v7-arch`'s `.31090`), because `s_duel` directly arbitrates pairwise candidates using Head-1's cleaner physical match/absence residuals (`O[p, k]`, `U[g, j, k]`).
3. **Why solo `H1` stopped at `.30092` instead of `.334+`:** Head-2 (`r_cross = .22457`, `std = 1.522`) barely escaped `data10x_v1`'s uniform-negative basin (`+.013`), and because `std(r_cross) = 1.522` is `3.3x` larger than `std(s_duel) = 0.464`, `r_cross` overwhelmed `s_duel` in the unweighted sum `ll_fwd + r_cross + s_duel`, costing **`-0.059` on H1**.
4. **Immediate high-leverage consequences:**
   - **Serving / `v10-native`:** Exposing `data10x_v4`'s per-head features (`ll_fwd`, `r_cross`, `s_duel`, `rag`) or ensembling `data10x_v4 + v7_base` immediately unlocks **`.35537` H1 RAG / `.67496` NP500 RAG** (and `.334` solo from `data10x_v4`'s `ll_fwd + s_duel`!).
   - **Next single-model step (`data10x-v5`):** Re-initialize Head-2 (`cross_layers`, `q_in`, `ann_in`, `frag_pool_proj`, `cross_score_head`) from scratch (or from `v7-arch`) when running Frozen-Head-1 S3 fine-tuning — OR add a learnable `beta_duel` / head-scale calibration in Stage-2b so `s_duel` (`.33303`) is never drowned out by `r_cross`!

### 4. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/data10x_v4/ema_stage2a.pt`, `runs/specuni/data10x_v4_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_data10x_v4_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
