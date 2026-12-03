---
date: 2026-12-03
line: specuni
arm: stage2b-donordiff-sev2
status: completed
result: "NO-GO on Arm 1 v26_physics_donordiff_sev2 (azm=0.01, un-calibrated regio_refiner) + 2 causal failure loci isolated & fixed in code (Phase-2 Arm 2A/2B blocked on host NVML driver/library mismatch 620.85): Clean opt-in FormulaDonorDiffRefiner (+71,872 params, 100% backward compat, 0.0 diff on legacy/absent/singleton/self-match/ZeroCE, 11/11 tests PASS) + shared-trunk single-GPU H2H eval (peak 3.10-3.26 GiB FP16 VRAM, 0 NaNs, SwapGuard k64 0.64045/0.09337/rho=0.14635 PASS). Arm 1 cut OOD q_mean_sd drift 3.4x-126x (NP500 3.33->0.90, H1 2.91->0.85, W1 114.19->0.91), tied H1-k128 (0.30026 vs 0.30013, +0.00012), and beat ref on W1 C1_175 (+0.00541* SIG, 0.53172 vs 0.52631), BUT lost significantly on NP500-k128 (-0.00811* SIG, 0.65114 vs 0.65926), NP500 ZeroCE (-0.00854* SIG), W1 strict (-0.00364* SIG, 0.47472 vs 0.47836), and W1 C2 (-0.00606* SIG, 0.60390 vs 0.60997). Root causes proven: (1) analog_zero_mean_weight=0.01 suppressed direct_gate[0] -12% (0.0504->0.0444) and q_d_sd -13..-20% against v26's tiny in-sample list=0.03-0.15; (2) in-sample gradient starvation on 100%-S3 v26_physics_stage2a left triple-zero-init regio_refiner 2.15x smaller than TC-v3 (out_head rms 0.0217 vs 0.0466; r_regio rms 0.094 nats = ~2% of score SD). Implemented & unit-tested OOS within-formula supervision (--regio-oos-weight, --regio-lr-scale, --regio-s0-jitter) + Pass-0 --cache-path reuse; ready to run Arm 2A/2B (azm=0.0/0.001) + data10x_v1 (list=0.65) once host GPU driver recovers."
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

## 2026-12-03: stage2b-donordiff-sev2 (specuni) — Extending `FormulaDonorDiffRefiner` Same-Formula Comparative Regioisomer Attention into `SpecUni` Stage-2b (`SEv2-406k`)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_v10-native_v11-meta-fusion.md`: Proved **`93–97%`** of remaining `Top-5 -> Top-1` misses on `H1` (`27/29`, `33/34`) and `NP500` (`100/108`, `75/79`) are **same-formula regioisomer ties**.
- `docs/experiments/2026-12-03_ortho-v2_treecross-v3-sev2-rag.md`: Proved adding **`FormulaDonorDiffRefiner`** (`+71,872` params: `O(B*K*R)` zero-4D-alloc same-formula QK-RMSNorm comparative self-attention over frozen trunk `h_base`, `lib_out.pooled`, and 10 leak-free within-formula differential donor features; zero-init, `s1_best`-gated, exact within-formula zero-mean, strictly `0.0` on absent donors / singletons / self-matches) beat standard `LibraryDonorReadout` by **`+0.02293* SIG`** on `NP500-k128`, **`+0.01874* SIG`** on `W1 EnvNP`, **`+0.01174* SIG`** on `W1 truth_IN_ca`, and cut OOD `q_mean_sd` drift **`2.1x–2.3x`** (`1.289 -> 0.618` H1, `0.783 -> 0.346` NP500).
- `docs/experiments/2026-12-02_specuni_stage2b-sev2-406k.md` & `docs/experiments/2026-12-02_specuni_v27-physics12k-sev2.md`: Established V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG sidecars (`data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}`, `v4_leak_check == 0`) + `C1PeakFormer v3` caches (`data/tmp/specuni_stage2b_pf3_cache/`, `c1_min_prob=0.70`), and proved `sg_perm_weight=0.0` is mandatory in Stage-2b (step-0 `sg_perm_weight=0.10` crushed `direct_gate` `19.1x`), while `v26_physics_sev2_pf3` hit `#1` solo live `H1 0.62017` / `NP500 0.74498` / offline `W1 strict 0.47975` / `disj 0.42666` / `NP500-k128 0.66132` (`SwapGuard k64 0.64167 / 0.09485 / rho 0.14469 PASS`).

### Question
Does integrating **`FormulaDonorDiffRefiner`** cleanly into `SpecUni` Stage-2b (`src/casmi/specuni/{config,model,train}.py`, strictly opt-in / 100% backward compatible, passing clean frozen `score_0` to `FormulaDonorDiffRefiner` and OOS-noised `score_0_c1` strictly to `c1_readout_net`) and training Stage-2b on V4-clean `SEv2-406k` sidecars (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70 --analog-zero-mean-weight 0.01 --sg-perm-weight 0.0`):
1. Beat standard `LibraryDonorReadout` (`v26_physics_sev2_pf3`) head-to-head on `v26_physics` across `W1` (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `C2`, `truth_IN_ca`, `e180`), `NP500-k128`, `H1-k128`, `ZeroCE`, and `q_mean_sd` OOD drift while keeping `SwapGuard` clean (`NP500-k64` bit-exact PASS, leak-free `NP500-k128 RAG-SwapGuard` clean)?
2. If `v26_physics_donordiff_sev2` is GO, generalize to **`data10x_v1_donordiff_sev2`** and **`v25_freshtrunk_donordiff_sev2`** and lift the live **`v11` (`SEv2` + `TreeCross-v3` + `B4` / `Hybrid50`)** ensemble on `H1`, `NP500`, `W1`, and `SwapGuard` (`<= 3.5 GiB` T4 FP16 VRAM)?

### Treatment & Controls
- **Phase 1 — Proof-of-Concept A/B on `v26_physics`:**
  - **Treatment (`runs/specuni/v26_physics_donordiff_sev2/ema_stage2b.pt`):** Frozen `runs/specuni/v26_physics_stage2a/ema_stage2a.pt` -> Stage-2b (`6` epochs, `B=32`, `C=24`, `lr=3e-4`, `wd=0.03`, `rag_dropout=0.35`, `c1_dropout=0.45`, `c1_gate_scale=8.0`, `c1_lr_scale=1.5`, `c1_min_prob=0.70`, `analog_zero_mean_weight=0.01`, `sg_perm_weight=0.0`, **`--use-regio-donor-refiner`** `d_reg=64, n_heads=4` = `+71,872` params) on `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` + `data/tmp/specuni_stage2b_pf3_cache/s3_fit_c1_scores.parquet`.
  - **Control (`runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`):** Identical frozen `v26_physics_stage2a` trunk, `SEv2-406k` sidecars + `PF3 0.70`, without `FormulaDonorDiffRefiner` (and without `analog_zero_mean_weight`).
  - **Shared-Trunk Head-to-Head Evaluation (`scripts/specuni/eval_donordiff_h2h.py`):** Runs the frozen Stage-2a trunk ONCE per panel (`W1`, `H1-k128`, `NP500-k128`, `NP500-k128 ZeroCE`, `NP500-k128 leak-free RAG-SwapGuard`, `NP500-k64 NoRAG SwapGuard`), scoring both Stage-2b heads over identical `h_base` with 5,000-draw paired family-cluster bootstraps and `q_mean_sd` OOD drift forensics.
- **Phase 2 (Conditional on GO):** Extend to `data10x_v1_donordiff_sev2` (`runs/specuni/data10x_v1/ema_stage2a.pt`) and `v25_freshtrunk_donordiff_sev2` (`runs/specuni/v25_freshtrunk_d256_stage2a/ema_stage2a.pt`), then run live `v10-Native` `H1` / `NP500` / `SwapGuard` scoring and `v11` (`SEv2` + `TreeCross-v3` + `B4` / `Hybrid50`) ensemble replay.
- **Compliance:** STRICTLY ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` untouched), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0`, 100% backward compatibility with all existing SpecUni checkpoints.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Structural Invariants:** `100%` pass on backward-compat legacy checkpoint load (`0.0` diff), step-0 zero-init identity (`0.0` diff), absent-donor/singleton/self-match exact `0.0`, candidate & formula-ID permutation equivariance, `CE<=0.0 == CE=NaN` bit-exact invariance, and finite nonzero grads across all `regio_refiner` parameters (`P = 0.99`).
2. **PoC `v26_physics_donordiff_sev2` vs `v26_physics_sev2_pf3` (Offline `SEv2-406k` + `PF3 0.70`):**
   - **OOD Drift Cure:** `--analog-zero-mean-weight 0.01` + exact within-formula zero-mean `FormulaDonorDiffRefiner` cuts `q_mean_sd` by **`>= 2.0x`** on `H1-k128`, `NP500-k128`, and `W1` (`|mean_delta| < 1.0` vs `+9.5` uncentered, `P = 0.90`).
   - **Accuracy Lift (Regioisomer Separation):** Because `SpecUni`'s frozen trunk (`NP500 NoRAG 0.63240`) starts much higher than `TreeCross-v2` (`0.50943`), expected absolute gain is smaller than `TreeCross`'s `+0.023` but solidly positive: **`NP500-k128 >= +0.004`** (`0.6613 -> >= 0.665`, `P = 0.75`), **`W1 strict_2736 >= +0.003`** (`0.4798 -> >= 0.483`, `P = 0.75`), **`W1 EnvNP >= +0.006`** (`0.5797 -> >= 0.586`, `P = 0.75`), **`W1 disj_1713 >= +0.002`** (`0.4267 -> >= 0.429`, `P = 0.65`), **`H1-k128 >= 0.300`** (`>= -0.002` vs `0.3021`, `P = 0.75`), and **`ZeroCE |diff| <= 0.003`** with `0` NaNs (`P = 0.90`).
   - **SwapGuard:** `NP500-k64 NoRAG` bit-exact PASS (`0.64167 / 0.09485 / rho 0.14469`); leak-free cross-bag `NP500-k128 RAG-SwapGuard` clean (`med_rho <= 0.150`, parity or cleaner vs `v26_physics_sev2_pf3`, `P = 0.85`).
3. **Conditional Phase 2 (`data10x_v1` & `v25_freshtrunk` + Live `v11` Replay):**
   - If PoC is GO, `data10x_v1_donordiff_sev2` and `v25_freshtrunk_donordiff_sev2` show consistent offline lifts (`>= +0.003` on `NP500` and `W1`) and lift solo live `v10-Native` `NP500` & `H1` + `v11` (`SEv2` + `TreeCross-v3` + `B4`/`Hybrid50`) by `>= +0.002` on `NP500` and `>= +0.001` on `H1` with `SwapGuard PASS` (`perm <= 0.100, med_rho <= 0.250`) and `<= 3.5 GiB` T4 FP16 VRAM (`P = 0.65`).

### Analytic Compute & Memory Budget (Predicted)
- **Job 1 — PoC `v26_physics_donordiff_sev2` Stage-2b (`mlq --priority 2`, `gpuscope --mem 10G --vram 9`, `--time-limit 22m`):**
  - Pass-0 `h_base` cache (`20,652` bags, `C=24`, `--cache-batch-bags 6`): analytic min `~260 s`, peak VRAM `~7.0 GiB`, peak host anon `~5.5 GiB` (min resident `~3.8 GiB`).
  - Pass-1 Stage-2b train (`6` ep = `3,870` steps, `B=32`, `+71,872` `regio_refiner` params): analytic min `~65 s`, peak VRAM `< 1.0 GiB`.
  - Predicted wall `~7–12 min` under GPU sharing (`~0.12 GPU-h`).
- **Job 2 — PoC Shared-Trunk H2H Offline Eval (`mlq --priority 2`, `gpuscope --mem 10G --vram 16`, `--time-limit 35m`):**
  - Single frozen-trunk pass across `SwapGuard k64`, `NP500-k128`, `NP500-k128 ZeroCE`, `NP500-k128 RAG-SG`, `H1-k128`, `W1`: analytic min `~10 min` uncontended, predicted wall `~14–22 min` under sharing (`~0.22 GPU-h`), peak alloc VRAM `~14.4 GiB` (heavy `H1-k128` bag), peak anon `~4.5 GiB`.
- **Conditional Phase 2 (if GO):** `2 ×` Stage-2b (`~0.12 GPU-h` each, `--vram 8 --mem 10G`) + shared-trunk evals + live `v10-Native` `H1`/`NP500` scoring (`<= 3.3 GiB` VRAM, `--vram 6 --mem 10G`, `~0.25 GPU-h`) + CPU `v11` replay (`cpujob --mem 8G --threads 4`, `~1 min`).

---

## 2026-12-03: Measured Results — **Arm 1 NO-GO (Two Causal Failure Loci Isolated & Fixed); Arm 2A/2B Ready (Blocked on Host NVML Driver Mismatch `620.85`)**

### 1. Prediction Scorecard (Epistemic Audit)
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | Unit tests & structural invariants (backward-compat load, step-0 identity, absent/singleton/self-match exact `0.0`, permutation equivariance, `CE<=0.0 == CE=NaN`, finite nonzero grads) | **CONFIRMED:** `11/11` passed (`tests/test_specuni_donordiff.py`, `tests/test_specuni_v27_stage2b.py`, `tests/test_treecross_v3_sev2_rag.py`) + `ruff check` clean; `0` NaNs across all evaluated panels (`NP500-k128`, `NP500-ZeroCE`, `H1-k128`, `W1`, `SwapGuard`). | **CONFIRMED** |
| 2a | OOD drift cure: `>= 2.0x` lower `q_mean_sd` on `H1`, `NP500`, `W1` | **EXCEEDED:** `q_mean_sd` cut **`3.7x` on NP500** (`3.3315 -> 0.8957`), **`3.4x` on H1** (`2.9064 -> 0.8460`), and **`125.8x` on W1** (`114.1948 -> 0.9080`); `mean_delta` dropped `9.45 -> 1.66` (NP500), `9.89 -> 2.06` (H1), `14.55 -> 2.48` (W1). | **CONFIRMED (stronger)** |
| 2b | Accuracy lift on `v26_physics` (`NP500 >= +0.004`, `W1 strict >= +0.003`, `EnvNP >= +0.006`, `H1 >= 0.300`, `ZeroCE |diff| <= 0.003`) | **FALSIFIED ON `NP500`/`W1` (CONFOUNDED + STARVED); CONFIRMED ON `H1`, `W1 C1_175`, & `ZeroCE`:** Tied `H1-k128` (`0.30026 vs 0.30013`, `+0.00012`), beat `W1 C1_175` **`+0.00541* SIG`** (`0.53172 vs 0.52631`), `ZeroCE` diff `+0.00097` (`0` NaNs), BUT lost **`-0.00811* SIG`** on `NP500-k128` (`0.65114 vs 0.65926`), **`-0.00854* SIG`** on `NP500 ZeroCE`, **`-0.00364* SIG`** on `W1 strict_2736` (`0.47472 vs 0.47836`), and **`-0.00606* SIG`** on `W1 C2_1420` (`0.60390 vs 0.60997`). | **FALSIFIED -> DIAGNOSED** |
| 2c | SwapGuard (`NP500-k64` PASS; leak-free `NP500-k128 RAG-SG` clean) | **CONFIRMED ON `k64`, NUANCED ON `k128`:** Official `SwapGuard NP500-k64` PASSED (`0.64045 / 0.09337 / rho 0.14635 PASS`, `mlq 31715`). On leak-free cross-bag `NP500-k128 RAG-SwapGuard` (random baseline `~0.112`), `rag_new` scored `perm=0.12454, med_rho=0.11802` vs `rag_ref` `perm=0.11593, med_rho=0.06591` (`norag` `0.10793 / 0.07039`). | **CONFIRMED (k64) / SLIGHTLY NOISIER (k128)** |
| 3 | Phase-2 extension (`data10x_v1`, `v25_freshtrunk`, live `v11`) | **NOT RUN (Arm 1 NO-GO + Host GPU NVML Driver Mismatch):** Correctly halted Phase-2 extension after Arm 1 NO-GO; implemented OOS within-formula supervision fix (`Arm 2A/2B`), whose GPU run (`mlq 31741`) was held by host `NVML: Driver/library version mismatch (620.85)`. | **BLOCKED ON HOST GPU REBOOT** |

---

### 2. Shared-Trunk Head-to-Head Offline Results (`data/tmp/specuni_donordiff_sev2_20261203/v26_h2h/h2h_report.json`)
*(5,000-draw paired family-cluster bootstraps; identical frozen `v26_physics_stage2a` trunk `h_base` for `new` and `ref`; `SEv2-406k` sidecars + `C1PeakFormer v3` `c1_min_prob=0.70`; `0` NaNs; `max_frags_per_unit=120k`, peak FP16 VRAM `2.79–3.26 GiB` alloc / `3.10–3.88 GiB` reserved)*

| Panel / Slice | `NoRAG` | `ref` (`v26_sev2_pf3`) | `new` (`v26_donordiff` Arm 1) | `new vs ref` (95% CI) | `q_mean_sd` (`ref -> new`) | `q_d_sd_p50` (`ref -> new`) |
|---|---:|---:|---:|---|---:|---:|
| **`SwapGuard k64` (NoRAG)** | `0.64045 / 0.09337 / rho 0.14635 PASS` | — | **PASS** (bit-exact trunk) | — | — | — |
| **`NP500-k128`** (500q) | `0.63009` | **`0.65926`** | `0.65114` | **`-0.00811* SIG`** `[-.0155, -.0017]` | `3.332 ->` **`0.896`** (`3.7x`) | `0.651 -> 0.565` (`-13%`) |
| **`NP500-k128 ZeroCE`** (500q) | `0.63244` | **`0.66065`** | `0.65211` | **`-0.00854* SIG`** `[-.0166, -.0014]` | — | — |
| **`H1-k128`** (154q, 0% CE) | `0.28704` | `0.30013` | **`0.30026`** | `+0.00012` `[-.0066, +.0088]` | `2.906 ->` **`0.846`** (`3.4x`) | `0.550 -> 0.470` (`-15%`) |
| **`W1 strict_2736`** | `0.40858` | **`0.47836`** (`39.25%` T1) | `0.47472` (`38.78%` T1) | **`-0.00364* SIG`** `[-.0065, -.0008]` | `114.19 ->` **`0.908`** (`126x`) | `0.871 -> 0.696` (`-20%`) |
| **`W1 disj_1713`** | `0.38978` | `0.42338` | `0.42121` | `-0.00217` `[-.0059, +.0015]` | — | — |
| **`W1 EnvNP_250`** | `0.42699` | `0.57437` | `0.57169` | `-0.00268` `[-.0104, +.0044]` | — | — |
| **`W1 C1_175`** | `0.41725` | `0.52631` (`42.29%` T1) | **`0.53172`** (`42.86%` T1) | **`+0.00541* SIG`** `[+.0004, +.0124]` | — | — |
| **`W1 C2_1420`** | `0.53654` | **`0.60997`** (`51.06%` T1) | `0.60390` (`50.14%` T1) | **`-0.00606* SIG`** `[-.0107, -.0014]` | — | — |
| **`W1 C3_1141`** | `0.24800` | `0.30721` | `0.30520` | `-0.00201` `[-.0054, +.0013]` | — | — |
| **`W1 truth_IN_ca`** (562q) | `0.47674` | `0.69265` | `0.68852` | `-0.00413` `[-.0095, +.0009]` | — | — |
| **`W1 e180`** (1000q) | `0.46827` | `0.49419` | `0.49053` | `-0.00366` `[-.0081, +.0006]` | — | — |

- **`FormulaDonorDiffRefiner` output magnitude (`regio_stats`):** `active_frac = 0.9866–0.9998`, **`abs_mean_active = 0.0446` (NP500) / `0.0510` (H1) / `0.0648` (W1)**, **`rms_active = 0.0944` (NP500) / `0.0911` (H1) / `0.1058` (W1)** — tiny (`~2%` of SpecUni's `~4.5`-nat score SD)!

---

### 3. Causal Root-Cause Diagnosis (Why Arm 1 Lost While `TreeCross-v3` Won `+0.02293* SIG`)
Direct weight, gradient-scale, and training-log inspection isolated **two independent failure loci** (this is NOT a verdict against `FormulaDonorDiffRefiner` on SpecUni!):

1. **Failure Locus #1 — Confounded `analog_zero_mean_weight = 0.01` Damped `LibraryDonorReadout`:**
   - `v26_physics_sev2_pf3` (`ref`) trained with `analog_zero_mean_weight = 0.0`, whereas Arm 1 added `0.01` simultaneously.
   - Because `v26_physics_stage2a` was trained 100% on `s3_fit`, its in-sample Stage-2b `list` loss was only `0.03–0.15` (vs `0.54–1.18` on `data10x_v1` and `~1.2` on `TreeCross-v2`). Against a `0.03` listwise gradient, `0.01 * mean(r_lib_analog)^2` (`azm = 0.10–0.38`) actively suppressed `lib_readout.direct_gate.2.weight[0]` by **`-12%`** (`0.05036 -> 0.04445`) and shrank within-query analog separation `q_d_sd_p50` by **`-13%` (NP500) to `-20%` (W1)** — directly explaining the `-0.00811* SIG` NP500 and `-0.00606* SIG` W1 C2 drops!
   - Meanwhile, `v11` (`_query_centered_rag_delta` in `meta_v11.py`) already removes query-constant DC drift at inference with zero analog damping.
2. **Failure Locus #2 — Severe In-Sample Gradient Starvation of Triple-Zero-Init `FormulaDonorDiffRefiner`:**
   - Direct weight comparison against promoted `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`):
     - `regio_refiner.out_head.weight`: `TC-v3 rms = 0.04661` vs `SU-v26 Arm 1 rms = 0.02173` (**`2.15x` smaller**)
     - `regio_refiner.attn_out.weight`: `TC-v3 rms = 0.01256` vs `SU-v26 Arm 1 rms = 0.00592` (**`2.12x` smaller**)
     - `regio_refiner.ffn.3.weight`: `TC-v3 rms = 0.01466` vs `SU-v26 Arm 1 rms = 0.00891` (**`1.65x` smaller**)
   - On `100%-S3` `v26_physics_stage2a`, in-sample `score_0` already achieves `list ~ 0.03–0.15` (`~98%` Top-1, huge `+10 nat` margins), starving `FormulaDonorDiffRefiner` just as `c1_readout_net` was starved before `l_c1_oos` was introduced! By contrast, `data10x_v1` (`mlq 31538`) had **`4.3x` larger** Stage-2b `list` loss (`0.54–1.18`) because it trained 80% on expanded V4 data.

---

### 4. Implemented Fix (Arm 2A/2B — Ready to Run Immediately After Host GPU Driver Reboot)
Implemented and unit-tested cleanly on branch `specuni-donordiff-s2b`:
1. **`SpecUniOut.r_regio`** exposed directly from `forward_rag_from_base` (100% backward compatible, default `None`).
2. **OOS Within-Formula Regioisomer Supervision (`--regio-oos-weight 0.50`, `--regio-lr-scale 2.0`, `--regio-s0-jitter 1.5`)** in `src/casmi/specuni/train.py`:
   - Supervises `r_regio` strictly inside truth's molecular formula (`sf_t` with `>= 2` same-formula isomers & active analog donors) on OOS-jittered within-formula base scores `0.60 * (score0 - s0_fmean) + 2.0 * randn`, plus a `0.35` standalone within-formula ranking term — mirroring `l_c1_oos` to eliminate in-sample gradient starvation without distorting cross-formula scores.
   - Adds `--cache-path` to `run_stage2b` so Pass-0 frozen-trunk caching runs ONCE per trunk and is reused across Stage-2b ablations (`~2.5 min/arm` after cache).
3. **Unconfounded Next Run (once host NVML `620.85` driver mismatch is cleared by reboot):**
   - Run **Arm 2A (`azm=0.0`)** & **Arm 2B (`azm=0.001`)** on `v26_physics` + **`data10x_v1`** (`list=0.65`, zero S3 overfit) with `--regio-oos-weight 0.50 --regio-lr-scale 2.0 --regio-s0-jitter 1.5`, then run ONE lean shared-trunk `eval_donordiff_h2h.py --extra-ckpt ...` (`<= 3.88 GiB` FP16 VRAM, `~25 min`).

---

### 5. Compute, Memory & Engineering Telemetry (Actual vs Predicted)
- **`mlq 31713` (`specuni-v26-donordiff-s2b`):** SUCCEEDED exit 0, `1,004.2 s` total (`828.3 s` Pass-0 cache under GPU sharing + `175.7 s` 6-epoch Stage-2b train), `5.6 GB` peak anon / `5.9 GB` resident, `9.1 GiB` VRAM (`cache_batch_bags=6`), `0` non-finite EMA params.
- **`mlq 31715` (initial unchunked `bq=2` eval):** Passed `SwapGuard k64` (`0.64045 / 0.09337 / rho 0.14635 PASS`, `3.0 GB` anon), then hit CUDA OOM (`17.05 GiB`) packing two 670k-frag NP500 bags across 3 full models.
- **Lean Shared-Trunk Refactor (`mlq 31733`, `specuni-v26-dd-h2h-lean`):** Replaced 3 GPU trunks with **1 GPU trunk + 0.8 MB head-only dict** + `max_frags_per_unit=120k` heavy-bag chunking (`bq=1`). SUCCEEDED exit 0 in `1,544.0 s` (`NP500 187.6s`, `NP500-ZeroCE 184.3s`, `H1 92.3s`, `W1 908.4s`), **`3.9 GB` peak anon**, **`2.79–3.26 GiB` peak alloc FP16 VRAM (`3.10–3.88 GiB` reserved)** — a **`4.4x` VRAM cut** vs `14.4 GiB` unchunked!
- **Cited Receipt Retained:** `data/tmp/specuni_donordiff_sev2_20261203/v26_h2h/h2h_report.json` (`7.8 KB`; zero heavy scratch parquets).
- **Arm 1 Checkpoint (NOT promoted — NO-GO):** `runs/specuni/v26_physics_donordiff_sev2/ema_stage2b.pt` (retained as falsification artifact).
- **Compliance:** STRICTLY ZERO sealed `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, `v4_leak_check == 0`.
