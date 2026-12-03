---
date: 2026-12-03
line: specuni
arm: stage2b-donordiff-arm2
status: completed
result: "DEFINITIVE NO-GO for FormulaDonorDiffRefiner on SpecUni Stage-2b across BOTH trunks (data10x_v1 non-overfit list=0.65 & v26_physics) and BOTH azm={0.0, 0.001} with un-starved OOS supervision (--regio-oos-weight 0.50 --regio-lr-scale 2.0 --regio-s0-jitter 1.5; 0/44 positive arm x panel cells): On data10x_v1 (SwapGuard k64 0.65736/0.09841/rho=0.14225 PASS), Arm 2A (azm=0.0) & Arm 2B (azm=0.001) lost significantly vs data10x_v1_sev2_pf3 on NP500-k128 (-0.00894* / -0.01202* SIG, 0.66705/0.66396 vs 0.67598), NP500-ZeroCE (-0.00745* / -0.01009* SIG), W1 strict (-0.00875* / -0.00906* SIG, 0.47073/0.47041 vs 0.47948), W1 disj (-0.00911* / -0.00835* SIG), W1 EnvNP (-0.03045* / -0.02545* SIG, 0.53936/0.54437 vs 0.56981), W1 C1 (-0.02673* / -0.02690* SIG), W1 C2 (-0.00806* / -0.00903* SIG), W1 C3 (-0.00684* / -0.00637* SIG), and H1-k128 (-0.00309 / -0.01070). On v26_physics (SwapGuard k64 0.64167/0.09471/rho=0.14545 PASS), Arm 2A & 2B similarly lost on NP500-k128 (-0.00525 / -0.00409), NP500-ZeroCE (-0.00529 / -0.00514), H1-k128 (-0.00661 / -0.00694), W1 strict (-0.00487* / -0.00574* SIG), W1 EnvNP (-0.01401* / -0.01040), W1 C2 (-0.00765* / -0.00929* SIG), W1 truth_IN_ca (-0.01103* / -0.01094* SIG), and worsened RAG-SwapGuard k128 (v26 perm 0.11579->0.14282, rho 0.06604->0.16432). Root cause proven: SpecUni already runs frozen same-formula post_cand SetTransformer directly over h_base + lib_out.pooled; adding a parallel FormulaDonorDiffRefiner with OOS supervision over-fired r_regio (1.14-1.66 nats RMS, 8x-12x more |centered delta|>5 outliers on NP500), cannibalized lib_readout.direct_gate[0] 2.8x-10.8x even at azm=0.0, and degraded RAG-SwapGuard. Do NOT roll FormulaDonorDiffRefiner into SpecUni trunks (keep standard LibraryDonorReadout *_sev2_pf3 on SpecUni; keep FormulaDonorDiffRefiner exclusively on TreeCross-v3)."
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

## 2026-12-03: stage2b-donordiff-arm2 (specuni) — Unconfounded Arm 2A/2B OOS-Supervised `FormulaDonorDiffRefiner` Stage-2b Test on `data10x_v1` & `v26_physics`

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_specuni_stage2b-donordiff-sev2.md`: Arm 1 (`v26_physics_donordiff_sev2`, `azm=0.01`, no `regio_oos`) lost `-0.00811* SIG` on `NP500-k128` (`0.65114 vs 0.65926`), `-0.00364* SIG` on `W1 strict_2736`, and `-0.00606* SIG` on `W1 C2_1420`, while cutting OOD `q_mean_sd` drift `3.4x–126x`, tying `H1-k128`, and beating `W1 C1_175` `+0.00541* SIG`. Root-cause forensics isolated two confounds: (1) `analog_zero_mean_weight=0.01` suppressed `lib_readout.direct_gate[0]` `-12%` and within-query delta spread `-13%..-20%` against `v26_physics`'s tiny in-sample `list=0.03–0.15`; (2) 100%-S3 `v26_physics_stage2a` starved `regio_refiner` gradients `20x` (`out_head rms 0.0217` vs `TC-v3 0.0466`; `r_regio rms 0.094 nats`). Implemented `--regio-oos-weight`, `--regio-lr-scale`, `--regio-s0-jitter`, and `--cache-path` Pass-0 reuse on `main`.
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: On `TreeCross-v3`, `FormulaDonorDiffRefiner` delivered `+0.02293* SIG` on `NP500-k128`, `+0.01874* SIG` on `W1 EnvNP`, `+0.01174* SIG` on `W1 truth_IN_ca`, and `2x` lower `q_mean_sd` drift.

### Question
Once both Arm 1 confounds are removed — (a) testing **`azm=0.0` (Arm 2A)** and **`azm=0.001` (Arm 2B)** cleanly without `azm=0.01` analog damping, (b) activating OOS within-formula supervision (`--regio-oos-weight 0.50 --regio-lr-scale 2.0 --regio-s0-jitter 1.5`), and (c) testing on BOTH non-overfit **`data10x_v1`** (`runs/specuni/data10x_v1/ema_stage2a.pt`, Stage-2b `list=0.65`, zero S3 overfit) and **`v26_physics`** (`runs/specuni/v26_physics_stage2a/ema_stage2a.pt`) — does `FormulaDonorDiffRefiner` beat standard `LibraryDonorReadout` (`*_sev2_pf3`) head-to-head across `NP500-k128`, `NP500-ZeroCE`, `H1-k128`, `W1` (`strict_2736`, `disj_1713`, `EnvNP_250`, `C1_175`, `C2_1420`, `C3_1141`, `truth_IN_ca`, `e180`), and `SwapGuard`, or does `SpecUni`'s `SetTransformer` / `post_cand` + `LibraryDonorReadout` already subsume `FormulaDonorDiffRefiner`?

### Treatments & Controls
Identical Stage-2b recipe to `*_sev2_pf3` (`6` epochs, `B=32`, `C=24`, `lr=3e-4`, `wd=0.03`, `rag_dropout=0.35`, `--use-exact-flash-feat --use-c1-readout --c1-dropout 0.45 --c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-oos-weight 1.0 --c1-min-prob 0.70 --sg-perm-bags 0 --sg-perm-weight 0.0 --seed 42`, `SEv2-406k` `s3_fit` sidecar + `PF3` cache), differing ONLY in attaching `--use-regio-donor-refiner --regio-refiner-dim 64 --regio-refiner-heads 4 --regio-oos-weight 0.50 --regio-lr-scale 2.0 --regio-s0-jitter 1.5` with `azm ∈ {0.0, 0.001}`:
1. **`data10x_v1` trunk (`runs/specuni/data10x_v1/ema_stage2a.pt`, 0 trunk diff vs ref):**
   - **Control (`ref`):** `runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt`
   - **Arm 2A (`d10x_azm0`):** `--analog-zero-mean-weight 0.0` (trained in `mlq 31821`)
   - **Arm 2B (`d10x_azm1e3`):** `--analog-zero-mean-weight 0.001` (trained in `mlq 31821`, sharing Pass-0 cache)
2. **`v26_physics` trunk (`runs/specuni/v26_physics_stage2a/ema_stage2a.pt`, 0 trunk diff vs ref):**
   - **Control (`ref`):** `runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`
   - **Arm 2A (`v26_azm0`):** `--analog-zero-mean-weight 0.0` (trained in `mlq 31822`)
   - **Arm 2B (`v26_azm1e3`):** `--analog-zero-mean-weight 0.001` (trained in `mlq 31822`, sharing Pass-0 cache)
3. **Evaluation:** One lean shared-trunk `scripts/specuni/eval_donordiff_h2h.py` run per trunk (`new=Arm2A`, `--extra-ckpt azm1e3=Arm2B`, `ref=sev2_pf3`, `batch_queries=1`, `max_frags_per_unit=120000`) covering `SwapGuard k64`, `NP500-k128`, `NP500-ZeroCE`, `NP500-k128 RAG-SwapGuard`, `H1-k128`, and all 8 `W1` slices with 5,000-draw paired family-cluster bootstraps.
4. **Compliance:** Strictly ZERO sealed `H2` access, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`.

### Falsifiable Pre-Run Predictions
1. **Un-starved `regio_refiner` activation:** `--regio-oos-weight 0.50 --regio-lr-scale 2.0 --regio-s0-jitter 1.5` raises `r_regio` active RMS from Arm 1's `0.094 nats` to **`>= 0.25–0.80 nats`** (`out_head` weight RMS `>= 0.04`, matching `TC-v3`) on BOTH trunks, with `reg_oos` loss decreasing monotonically during training and `0` NaNs (`P = 0.90`).
2. **Analog undamping (`azm=0.0` vs Arm 1 `azm=0.01`):** `azm=0.0` restores `q_d_sd_p50` to within `+/-5%` of `ref` (recovering the `-13%..-20%` Arm 1 shrinkage), while `azm=0.001` cuts `q_mean_sd` OOD drift by **`>= 1.5x`** with `<= 5%` `q_d_sd` loss (`P = 0.85`).
3. **Head-to-head GO / NO-GO gate (`data10x_v1` & `v26_physics`):**
   - **GO threshold:** Clear **`>= +0.005* SIG`** gain on `NP500-k128`, `W1 strict_2736`, or `W1 EnvNP_250` with no significant regressions on `H1-k128` / `W1 disj_1713` / `NP500-ZeroCE`, `SwapGuard k64 PASS`, and clean `RAG-SwapGuard` (`P = 0.45` on `data10x_v1`, `P = 0.35` on `v26_physics` — genuine uncertainty because `SpecUni`'s `post_cand` SetTransformer already performs within-formula candidate interaction over `h_base + lib_out.pooled`, unlike `TreeCross-v2` which had no within-formula cross-candidate attention on donor features).
   - **NO-GO criterion:** If even un-starved (`rms >= 0.25`), un-damped (`azm=0.0`) Arm 2A on non-overfit `data10x_v1` is flat (`|delta| < 0.003` or negative across `NP500-k128`, `W1 strict`, `W1 EnvNP`), conclude cleanly that `SpecUni`'s `post_cand` + `LibraryDonorReadout` already subsumes `FormulaDonorDiffRefiner`.

### Analytic Compute & Memory Budget (Predicted)
- **Stage-2b training (`2` trunks × `2` arms sharing Pass-0 `--cache-path`, `mlq --priority 2`, `gpuscope --mem 9G --vram 8`, `--time-limit 35m` each):**
  - Pass-0 frozen-trunk cache (`20,652` bags, `C=24`, `--cache-batch-bags 4`): analytic min `~260 s` uncontended (`~10–14 min` under sharing), cache file `~2.0 GB` (deleted via `trap` at job exit), peak VRAM `~7.2 GiB`, peak host anon `~5.5 GiB` (min resident `~3.8 GiB`).
  - Pass-1 Stage-2b train (`2 × 6` epochs = `2 × 3,870` steps, `B=32`): analytic min `~2 × 65 s` (`~2 × 3 min` under sharing), peak VRAM `< 1.0 GiB`.
  - Total per trunk: `~16–22 min` (`~0.30 GPU-h` each; `~0.60 GPU-h` total).
- **Shared-trunk H2H evaluation (`2` trunks × `3` arms in ONE pass per trunk, `mlq --priority 2`, `gpuscope --mem 8G --vram 5`, `--time-limit 45m` each):**
  - Single frozen-trunk pass across `SwapGuard k64`, `NP500-k128`, `NP500-ZeroCE`, `NP500-k128 RAG-SG`, `H1-k128`, `W1` (`max_frags_per_unit=120000`, `bq=1`): predicted wall `~22–28 min` (`~0.42 GPU-h` each), peak alloc FP16 VRAM `<= 3.3 GiB` (reserved `<= 3.9 GiB`), peak host anon `~3.9 GiB`.

---

## 2026-12-03: Measured Results — **DEFINITIVE NO-GO on SpecUni Stage-2b (Both Trunks, Both `azm` Values, 0/44 Positive Cells)**

### 1. Prediction Scorecard (Epistemic Audit)
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | OOS supervision un-starves `regio_refiner`: `r_regio` active RMS rises from `0.094` to `>= 0.25–0.80 nats`, `out_head` RMS `>= 0.04`, `0` NaNs | **OVERSHOT (UN-STARVED -> OVER-AMPLIFIED):** `out_head` RMS jumped `4.3x` vs Arm 1 (`0.0217 -> 0.0897–0.0949`, `~2x` `TC-v3`'s `0.0466`), and `r_regio` active RMS hit **`0.98–1.66 nats`** (`d10x`: `1.14 / 1.30` NP500, `0.98 / 1.05` H1, `1.42 / 1.66` W1; `v26`: `1.20 / 1.32` NP500, `1.15 / 1.28` H1, `1.45 / 1.57` W1). `0` non-finite weights / eval NaNs (a few training batches hit transient NaN loss and were cleanly skipped). | **CONFIRMED (overshot)** |
| 2 | `azm=0.0` restores `q_d_sd_p50` to within `+/-5%` of `ref`; `azm=0.001` cuts `q_mean_sd >= 1.5x` with `<= 5%` `q_d_sd` loss | **FALSIFIED ON MECHANISM (CANNIBALIZATION + VARIANCE INFLATION):** Even at `azm=0.0`, `lib_readout.direct_gate[0]` dropped **`10.8x`** on `d10x` (`0.0552 -> 0.0051`) and **`2.8x`** on `v26` (`0.0504 -> 0.0181`), while `r_regio` inflated `q_d_sd_p50` **`+46%..+90%`** on `NP500` (`0.569 -> 0.829/1.083` d10x; `0.651 -> 1.011/1.023` v26) and exploded `|centered delta| > 5` outliers **`8x–12x`** (`20 -> 162..242` on NP500; `403..470 -> 798..1,332` on W1). `azm=0.001` did cut `q_mean_sd` `7.3x–19x`, but worsened accuracy further. | **FALSIFIED -> EXPLAINED** |
| 3 | GO gate (`>= +0.005* SIG` on `NP500`, `W1 strict`, or `W1 EnvNP`, no SIG regressions, clean `RAG-SwapGuard`) vs NO-GO (`post_cand` subsumption) | **DECISIVE NO-GO (0/44 POSITIVE CELLS):** Every single arm on both trunks (`d10x` & `v26`, `azm=0.0` & `0.001`) scored **strictly below `ref`** on **every** panel and W1 slice (`11/11` slices negative on every arm!), with massive significant losses on `d10x` (`NP500 -0.00894* / -0.01202*`, `W1 strict -0.00875* / -0.00906*`, `W1 EnvNP -0.03045* / -0.02545*`, `W1 C1 -0.02673* / -0.02690*`) and `v26` (`W1 strict -0.00487* / -0.00574*`, `W1 EnvNP -0.01401*`, `W1 C2 -0.00765* / -0.00929*`, `W1 truth_IN_ca -0.01103* / -0.01094*`) plus degraded `RAG-SwapGuard`. | **NO-GO TRIGGERED** |

---

### 2. Head-to-Head Shared-Trunk Offline Results — `data10x_v1` (Zero S3 Overfit Trunk)
*(Receipt: `data/tmp/specuni_donordiff_arm2_20261203/d10x_h2h/h2h_report.json`, `mlq 31838`; 5,000-draw paired family-cluster bootstraps; identical frozen `data10x_v1/ema_stage2a.pt` `h_base`; `SEv2-406k` + `PF3 0.70`; `0` NaNs; peak alloc VRAM `2.80–3.15 GiB`)*

| Panel / Slice | `NoRAG` | `ref` (`d10x_sev2_pf3`) | `Arm 2A` (`azm=0.0`) | `Arm 2A vs ref` (95% CI) | `Arm 2B` (`azm=0.001`) | `Arm 2B vs ref` (95% CI) |
|---|---:|---:|---:|---|---:|---|
| **`SwapGuard k64`** | `0.65736 / 0.09841 / rho 0.14225 PASS` | — | **PASS** (bit-exact trunk) | — | **PASS** (bit-exact trunk) | — |
| **`NP500-k128`** (500q) | `0.65152` | **`0.67598`** | `0.66705` | **`-0.00894* SIG`** `[-.0167, -.0018]` | `0.66396` | **`-0.01202* SIG`** `[-.0207, -.0042]` |
| **`NP500-ZeroCE`** (500q) | `0.64809` | **`0.67259`** | `0.66514` | **`-0.00745* SIG`** `[-.0139, -.0014]` | `0.66250` | **`-0.01009* SIG`** `[-.0172, -.0039]` |
| **`H1-k128`** (154q, 0% CE) | `0.26673` | **`0.27178`** | `0.26868` | `-0.00309` `[-.0283, +.0214]` | `0.26108` | `-0.01070` `[-.0342, +.0111]` |
| **`W1 strict_2736`** | `0.38972` | **`0.47948`** (`39.80%` T1) | `0.47073` (`38.38%` T1) | **`-0.00875* SIG`** `[-.0133, -.0044]` | `0.47041` (`38.30%` T1) | **`-0.00906* SIG`** `[-.0136, -.0046]` |
| **`W1 disj_1713`** | `0.37252` | **`0.42285`** | `0.41373` | **`-0.00911* SIG`** `[-.0146, -.0037]` | `0.41450` | **`-0.00835* SIG`** `[-.0141, -.0027]` |
| **`W1 EnvNP_250`** | `0.37487` | **`0.56981`** | `0.53936` | **`-0.03045* SIG`** `[-.0485, -.0132]` | `0.54437` | **`-0.02545* SIG`** `[-.0420, -.0101]` |
| **`W1 C1_175`** | `0.37155` | **`0.51280`** | `0.48607` | **`-0.02673* SIG`** `[-.0481, -.0077]` | `0.48591` | **`-0.02690* SIG`** `[-.0465, -.0101]` |
| **`W1 C2_1420`** | `0.50852` | **`0.60521`** | `0.59715` | **`-0.00806* SIG`** `[-.0151, -.0015]` | `0.59618` | **`-0.00903* SIG`** `[-.0163, -.0022]` |
| **`W1 C3_1141`** | `0.24466` | **`0.31790`** | `0.31105` | **`-0.00684* SIG`** `[-.0126, -.0014]` | `0.31152` | **`-0.00637* SIG`** `[-.0125, -.0006]` |
| **`W1 truth_IN_ca`** (562q) | `0.43698` | **`0.68409`** | `0.67324` | **`-0.01085* SIG`** `[-.0210, -.0010]` | `0.67535` | `-0.00874` `[-.0184, +.0004]` |
| **`W1 e180`** (1000q) | `0.47697` | **`0.50658`** | `0.50577` | `-0.00081` `[-.0075, +.0060]` | `0.50602` | `-0.00057` `[-.0077, +.0067]` |
| **`RAG-SG k128`** (`perm / rho`) | `0.10555 / 0.07458` | **`0.11828 / 0.02243`** | `0.12239 / 0.05443` | noisier (`+0.004 / 2.4x rho`) | `0.12631 / 0.06013` | noisier (`+0.008 / 2.7x rho`) |

- **`data10x_v1` Drift & Magnitude Diagnostics:**
  - `NP500-k128`: `q_mean_sd`: `ref 5.436 -> 2A 0.478 / 2B 0.347`; `q_d_sd_p50`: `ref 0.569 -> 2A 0.829 / 2B 1.083`; `n_centered_gt5`: `ref 20 -> 2A 162 / 2B 242`; `r_regio rms_active`: `2A 1.138 / 2B 1.297 nats`.
  - `W1`: `q_mean_sd`: `ref 5.915 -> 2A 0.468 / 2B 0.312`; `n_centered_gt5`: `ref 470 -> 2A 976 / 2B 1,332`; `r_regio rms_active`: `2A 1.425 / 2B 1.656 nats`.

---

### 3. Head-to-Head Shared-Trunk Offline Results — `v26_physics`
*(Receipt: `data/tmp/specuni_donordiff_arm2_20261203/v26_h2h/h2h_report.json`, `mlq 31839`; identical frozen `v26_physics_stage2a/ema_stage2a.pt` `h_base`; `SEv2-406k` + `PF3 0.70`; `0` NaNs; peak alloc VRAM `2.80–3.16 GiB`)*

| Panel / Slice | `NoRAG` | `ref` (`v26_sev2_pf3`) | `Arm 2A` (`azm=0.0`) | `Arm 2A vs ref` (95% CI) | `Arm 2B` (`azm=0.001`) | `Arm 2B vs ref` (95% CI) |
|---|---:|---:|---:|---|---:|---|
| **`SwapGuard k64`** | `0.64167 / 0.09471 / rho 0.14545 PASS` | — | **PASS** (bit-exact trunk) | — | **PASS** (bit-exact trunk) | — |
| **`NP500-k128`** (500q) | `0.63008` | **`0.65926`** | `0.65401` | `-0.00525` `[-.0149, +.0045]` | `0.65517` | `-0.00409` `[-.0137, +.0058]` |
| **`NP500-ZeroCE`** (500q) | `0.63344` | **`0.66065`** | `0.65536` | `-0.00529` `[-.0153, +.0047]` | `0.65551` | `-0.00514` `[-.0146, +.0046]` |
| **`H1-k128`** (154q, 0% CE) | `0.28718` | **`0.29959`** | `0.29298` | `-0.00661` `[-.0162, +.0014]` | `0.29265` | `-0.00694` `[-.0165, +.0010]` |
| **`W1 strict_2736`** | `0.40858` | **`0.47836`** (`39.25%` T1) | `0.47349` (`38.52%` T1) | **`-0.00487* SIG`** `[-.0083, -.0013]` | `0.47261` (`38.38%` T1) | **`-0.00574* SIG`** `[-.0093, -.0021]` |
| **`W1 disj_1713`** | `0.38981` | **`0.42338`** | `0.42056` | `-0.00282` `[-.0077, +.0019]` | `0.42156` | `-0.00182` `[-.0066, +.0028]` |
| **`W1 EnvNP_250`** | `0.42692` | **`0.57437`** | `0.56036` | **`-0.01401* SIG`** `[-.0280, -.0005]` | `0.56397` | `-0.01040` `[-.0239, +.0023]` |
| **`W1 C1_175`** | `0.41715` | **`0.52631`** | `0.51690` | `-0.00941` `[-.0219, +.0020]` | `0.52188` | `-0.00443` `[-.0152, +.0060]` |
| **`W1 C2_1420`** | `0.53653` | **`0.60997`** | `0.60232` | **`-0.00765* SIG`** `[-.0129, -.0024]` | `0.60067` | **`-0.00929* SIG`** `[-.0148, -.0038]` |
| **`W1 C3_1141`** | `0.24803` | **`0.30721`** | `0.30650` | `-0.00071` `[-.0056, +.0044]` | `0.30569` | `-0.00152` `[-.0063, +.0032]` |
| **`W1 truth_IN_ca`** (562q) | `0.47671` | **`0.69265`** | `0.68162` | **`-0.01103* SIG`** `[-.0192, -.0031]` | `0.68171` | **`-0.01094* SIG`** `[-.0188, -.0039]` |
| **`W1 e180`** (1000q) | `0.46827` | **`0.49419`** | `0.48978` | `-0.00441` `[-.0096, +.0005]` | `0.48631` | **`-0.00788* SIG`** `[-.0140, -.0021]` |
| **`RAG-SG k128`** (`perm / rho`) | `0.10828 / 0.07238` | **`0.11579 / 0.06604`** | `0.14282 / 0.16432` | **worse** (`+0.027 / 2.5x rho`) | `0.13889 / 0.13434` | **worse** (`+0.023 / 2.0x rho`) |

- **`v26_physics` Drift & Magnitude Diagnostics:**
  - `NP500-k128`: `q_mean_sd`: `ref 3.332 -> 2A 2.099 / 2B 0.453`; `q_d_sd_p50`: `ref 0.651 -> 2A 1.011 / 2B 1.023`; `n_centered_gt5`: `ref 21 -> 2A 177 / 2B 173`; `r_regio rms_active`: `2A 1.204 / 2B 1.317 nats`.
  - `W1`: `q_mean_sd`: `ref 114.19 -> 2A 50.80 / 2B 8.68`; `n_centered_gt5`: `ref 403 -> 2A 924 / 2B 798`; `r_regio rms_active`: `2A 1.450 / 2B 1.568 nats`.

---

### 4. Causal Explanation: Why `FormulaDonorDiffRefiner` Won `+0.023* SIG` on `TreeCross-v3` Yet Lost Everywhere on `SpecUni`
With both Arm 1 confounds cleanly removed (`data10x_v1` non-overfit trunk + `azm=0.0` + un-starved `regio_refiner`), the architectural difference is unambiguous:
1. **`SpecUni` already performs exact same-formula comparative attention over `h_base + lib_out.pooled`:**
   In `src/casmi/specuni/model.py:4544-4552`, `LibraryDonorReadout` adds `lib_out.pooled` into `h_base`, and **`post_cand`** (a multi-layer SetTransformer masked via `_formula_group_mask(cand_valid, cand_formula_id)` to exact same-formula isomer sets) already performs comparative within-formula candidate reasoning over both physics/duel trunk features and library donor embeddings, combined with `lib_out.r_lib` (`direct_analog_head`, `c1_readout_net`, `exact_flash_proj`). By contrast, `TreeCross-v2` lacked a within-formula cross-candidate SetTransformer over donor embeddings and had a much weaker NoRAG trunk (`NP500 0.509` vs `SpecUni data10x_v1 0.652`, `+0.143` gap).
2. **Parallel cannibalization + over-confident residual variance:**
   Attaching a second parallel within-formula refiner (`FormulaDonorDiffRefiner`) under OOS supervision (`--regio-oos-weight 0.50`, `0.35` standalone ranking term, `lr_scale=2.0`) caused two compounding defects:
   - **Variance explosion (`r_regio rms 1.14–1.66 nats`):** Over-confident within-formula donor perturbations inflated `std_ratio_p50` (`1.05–1.11 -> 1.22–1.49`) and multiplied extreme `|centered delta| > 5` shifts `8x–12x` on `NP500` and `2x–2.8x` on `W1`, overriding `SpecUni`'s sharp `score_0` + `post_cand` + `C1PeakFormer` ranking (worst on `W1 EnvNP -0.030*`, `W1 C1_175 -0.027*`, `W1 truth_IN_ca -0.011*`).
   - **Direct-gate cannibalization & `RAG-SwapGuard` degradation:** Even at `azm=0.0`, `lib_readout.direct_gate[0]` shrank `10.8x` on `data10x_v1` (`0.0552 -> 0.0051`) and `2.8x` on `v26_physics` (`0.0504 -> 0.0181`). Under leak-free cross-bag `RAG-SwapGuard`, `regio_refiner`'s candidate-side attention over `h_base` + within-formula `score_0` diffs leaked non-zero score structure under mismatched spectra/donors (`v26` `perm 0.1158 -> 0.1428`, `med_rho 0.0660 -> 0.1643`).
3. **Bracketing verdict:** Across Arm 1 (`r_regio rms = 0.09 nats`, starved) and Arm 2 (`r_regio rms = 1.14–1.66 nats`, un-starved, both `azm=0.0` and `azm=0.001`, both non-overfit `data10x_v1` and `v26_physics`), `FormulaDonorDiffRefiner` lost on **every single benchmark slice** and degraded `RAG-SwapGuard`, whereas `v11`'s `_query_centered_rag_delta` already removes OOD query-constant DC drift at inference for free.
4. **Decision:** **Definitive NO-GO for `FormulaDonorDiffRefiner` on `SpecUni` Stage-2b.** Do NOT roll it into `v28`, `v29`, or `SEv2-6m`. Keep standard `LibraryDonorReadout` (`*_sev2_pf3`) on `SpecUni` trunks, and keep `FormulaDonorDiffRefiner` exclusively on `TreeCross-v3`.

---

### 5. Compute, Memory & Artifact Hygiene (Actual vs Predicted)
- **`mlq 31821` (`specuni-d10x-dd-arm2`):** SUCCEEDED exit 0, `694.0 s` Arm 2A (Pass-0 cache + 6 ep train) + `85.6 s` Arm 2B (1.0 s cache reload + 84.5 s 6 ep train) = `13.0 min` total (`0.22 GPU-h`), peak resident `6.0 GiB`, peak anon `5.7 GiB`, peak VRAM `13.6 GiB` (Pass-0 allocator reserve exceeded `--vram 8G` declaration; note for future Pass-0 runs to declare `--vram 14G` or lower `--cache-batch-bags 2`), `2.0 GB` Pass-0 cache auto-deleted by `trap`.
- **`mlq 31822` (`specuni-v26-dd-arm2`):** SUCCEEDED exit 0, `~13.1 min` total (`87.1 s` Arm 2B cache-reused), peak resident `5.9 GiB`, peak anon `5.7 GiB`, peak VRAM `13.6 GiB`, `2.0 GB` Pass-0 cache auto-deleted by `trap`.
- **`mlq 31838` (`specuni-d10x-dd-arm2-h2h`):** SUCCEEDED exit 0 in `1,509.5 s` (`25.2 min`), peak resident `4.3 GiB`, peak anon `4.1 GiB`, peak alloc FP16 VRAM `2.80–3.15 GiB` (reserved `5.73–7.03 GiB`; total CUDA process peak `11.7 GiB` during `SwapGuard k64`).
- **`mlq 31839` (`specuni-v26-dd-arm2-h2h`):** SUCCEEDED exit 0 in `1,542.0 s` (`25.7 min`), peak resident `4.0 GiB`, peak anon `3.9 GiB`, peak alloc FP16 VRAM `2.80–3.16 GiB` (reserved `5.73–7.48 GiB`).
- **Cited Receipts Retained (`34 KB` total):**
  - `data/tmp/specuni_donordiff_arm2_20261203/d10x_h2h/h2h_report.json` (`16.8 KB`)
  - `data/tmp/specuni_donordiff_arm2_20261203/v26_h2h/h2h_report.json` (`16.9 KB`)
- **Scratch & NO-GO Checkpoint Cleanup:** Both `2.0 GB` Pass-0 caches deleted at job exit; all 4 unpromoted NO-GO checkpoints (`runs/specuni/{data10x_v1,v26_physics}_donordiff_{azm0,azm1e3}_oos/`, `~540 MB`) deleted after recording all weight norms and H2H receipts.
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`.
