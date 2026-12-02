---
date: 2026-12-02
line: v10-native
arm: rc2-precheck
status: completed
result: "HOLD RC2 FROM SEALED H2 GATE: (1) v19_peakduel_s3_pf2 (mlq 31422, 1019.9s, 5.8G RSS, 14.4G FP16 VRAM, SwapGuard .63149/.09653/rho .12580 PASS) edged v19_peakduel_s3_c1rag on W1 strict_2736 (.50247->.50325, +0.00078 NS), disj_1713 (+0.00157), EnvNP (+0.00346), C2_1420 (+0.00331), but REGRESSED on live v10-Native H1 (-0.01018: .59881 vs .60899) and NP500 (-0.00583: .72537 vs .73120) despite identical NoRAG (.61399 vs .61395; .72942 vs .72940). (2) Unsealed v10-Native RC2 Precheck (mlq 31427, 7 checkpoints scored once/panel with CE<=0.0 fix + global_sd + pi_bias=-2.40 + live C1PeakFormer v2 + library_gnps 404k + SpecEmbed-ANN v1 Union RAG; 100.0% coverage, 0 NaNs, 0 dup mkeys, v4_leak_check=0, peak 3.229G FP16 VRAM, all SwapGuard PASS): RC1+Calib (H1 0.62570 [53.90% T1] / NP500 0.75240 [65.60% T1] / SG 0.66472/0.09589/rho 0.11839 PASS) STRICTLY BEAT ALL RC2 arms on BOTH H1 and NP500: RC2-A (0.60679 [-0.01891* SIG] / 0.74389 [-0.00850 NS]), RC2-B (0.61346 [-0.01224 NS] / 0.73728 [-0.01511* SIG]), RC2-C (0.61885 [-0.00685 NS] / 0.74217 [-0.01023* SIG]), RC2-5m (0.61507 [-0.01063* SIG] / 0.74386 [-0.00853* SIG]). (3) ROOT CAUSE ISOLATED: v21_zeroce_peakduel_pf2 is #1 ALL-TIME solo on Zero-CE H1 NoRAG (0.64445, +0.030 over every other model) and lifts ensemble H1 NoRAG +0.01182 (0.62978->0.64160), BUT all 3 pf2 Stage-2b checkpoints (trained with c1_gate_scale=24.0, c1_lr_scale=3.0 on 108k data/library) fire 2.5-3x more nuclear +10 to +21.3 logit C1/RAG spikes under 404k library_gnps Union RAG that are 92-100% FALSE POSITIVES (H1 >10: v21_pf2 1/16 true [93.8% FP], v19_pf2 1/13 true [92.3% FP]; NP500 >10: 0/24 & 0/16 [100% FP]), collapsing v21_pf2 H1 RAG by -0.03734 (0.64445->0.60711). Diagnostic rag-norag<=+4.0 clip immediately recovers +0.00455 to +0.01355 H1 and +0.00320 to +0.00569 NP500 across RC2 arms (and +0.00412 NP500 on RC1+Calib to 0.75652). Keep RC1+Calib as incumbent; fix C1/RAG calibration on 404k library_gnps before promoting v21/pf2 to H2."
topics:
  - kaggle-serving
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
---

## 2026-12-02: rc2-precheck (v10-native) — Stage-2b `C1PeakFormer v2` for `v19_peakduel_s3` + Unsealed `v10-Native RC2` Ensemble Precheck

### Question
1. **Stage-2b `C1PeakFormer v2` alignment for `v19_peakduel_s3`:** Does retraining Stage-2b (`6` epochs, `~141k` trainable params, eager) on the frozen `runs/specuni/v19_peakduel_s3/ema_stage2a.pt` trunk using the existing V4-clean `C1PeakFormer v2` score cache (`data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/`) improve `W1 strict_2736` (especially `C1_175`, `truth_IN_ca`, `disj_1713`), `H1-k128`, and `NP500-k128` over `runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt` while preserving `SwapGuard PASS` (`perm <= 0.100`, `med_rho <= 0.250`)?
2. **Unsealed `v10-Native RC2` 4-Model Ensemble Selection:** On unsealed `H1` (`154q`, 100% Zero-CE), `NP500` (`500q`, V4-embargoed), and `SwapGuard` (`NP500-k64`) — with `main` defaults (`CE <= 0.0` sentinel fix, `global_sd` ensembling, `pi_bias=-2.40, w_hm_adv=0.35`, live `C1PeakFormer v2`, `library_gnps 404k`, and `SpecEmbed-ANN v1` Union RAG; ZERO LightGBM/`s2`/`e0`/`Fwd`/`pc_sids`, ZERO NIST, ZERO sealed `H2`) — which 4-model ensemble at the T4 budget (`<= 4 GiB` FP16 VRAM, `<= 16 min` proj 2xT4 400q) dominates `RC1+Calib` and should advance to the sealed `H2` gate?
   - `RC1+Calib`: `v19_c1rag + data10x_v3_c1rag + data10x_v1_c1rag + v7_arch_c1_unified_v3` (exact `RC1` roster under identical `CE<=0.0` fix + Union RAG + `global_sd` + `pi_bias=-2.40`)
   - `RC2-A`: `v21_pf2 + v19_pf2 + data10x_v1_pf2 + data10x_v3_c1rag`
   - `RC2-B`: `v21_pf2 + v19_pf2 + data10x_v1_pf2 + v7_arch_c1_unified_v3`
   - `RC2-C`: `v21_pf2 + v19_pf2 + data10x_v3_c1rag + v7_arch_c1_unified_v3`
   - `RC2-5m`: 5-model diagnostic (`v21_pf2 + v19_pf2 + data10x_v1_pf2 + data10x_v3_c1rag + v7_arch_c1_unified_v3`)

### Prior Findings Checked
`python -m casmi.records find pf2 rc1 v10-native`, `find global_sd pi_bias rc1`:
- `2026-12-02_specuni_stage2b-pf2-v1.md`: Patched all 7 `CE<=0.0` sites (`torch.isfinite(ce) & (ce > 0.0)`) and trained `v21_zeroce_peakduel_pf2` (`H1-k128 RAG .31370->.31914 [+0.00544]`, `W1 strict .50116->.50393 [+0.00277]`, `W1 truth_IN_ca .83421->.85009 [+0.01589]`, `SwapGuard PASS`) and `data10x_v1_pf2` (`W1 truth_IN_ca .85564->.86055 [80.07% T1]`, `W1 C1_175 +0.00386`, `SwapGuard .65653/.09757/rho .14342 PASS`). Noted `--eval-batch-queries 1` stays `<= 14.4 GiB` FP16 VRAM (vs `27.5 GiB` at `bq=2`).
- `2026-12-01_v10-native_top1-calib.md`: `global_sd` + `pi_bias=-2.40, w_hm_adv=0.35` lifted `Arm D` (`RC1`) on `H1` `0.61816 -> 0.62570 (+0.00754)`, `NP500` `0.73602 -> 0.75204 (+0.01602, Top-1 +2.40pp)`, `SwapGuard 0.66472/0.09592/rho 0.11352 PASS`. Also showed `v21_zeroce_peakduel_c1rag` is `#1` solo on Zero-CE `H1` (`0.63485` RAG / `0.65056` NoRAG).
- `2026-12-01_v10-native_v3.md`: Live `C1PeakFormer v2` dominated `C1NeuralMatcher v3` 6/6 across H1 and NP500.

### Predictions (Pre-Run)
1. **`v19_peakduel_s3_pf2` vs `v19_peakduel_s3_c1rag`:** Expect `+0.001` to `+0.005` MRR on `W1 strict_2736` (larger on `truth_IN_ca` `+0.005` to `+0.015` and `disj_1713` `+0.001` to `+0.004`), neutral-to-positive on `H1-k128` (`-0.002` to `+0.006`) and `NP500-k128` (`-0.002` to `+0.002`), and `SwapGuard PASS` (`perm <= 0.100`, `med_rho <= 0.250`).
2. **`v10-Native RC2` vs `RC1+Calib`:**
   - **H1 (`154q`, Zero-CE):** Adding `v21_zeroce_peakduel_pf2` + `CE<=0.0` sentinel fix should lift `RC2-A/B/C` by `+0.005` to `+0.015` over `RC1+Calib` (`>= 0.632` default MRR@25).
   - **NP500 (`500q`, normal CE):** `RC2-A` and `RC2-B` should match or beat `RC1+Calib` (`>= 0.752` default MRR@25).
   - **SwapGuard (`NP500-k64`):** All `RC2` arms PASS (`perm <= 0.100`, `med_rho <= 0.250`, `right >= 0.662`).
   - **T4 Budget & Invariants:** `0` NaNs, `0` dup `metric_key`s, `100.0%` coverage, `v4_leak_check=0`, peak FP16 VRAM `<= 4.0 GiB` at `batch_queries=1`, projected 2xT4 400q Stage-2 wall time `<= 16 min` for 4-model arms.

### Compute & Memory Budget
1. **Job 1 (`mlq 31422`) — `v19_peakduel_s3_pf2` Stage-2b + 5-panel eval (`scripts/specuni/run_stage2b_pf2.py --eval-batch-queries 1`):**
   - Predicted: `13–15 min`, `<= 6.5 GiB` anon RSS (`--memory 10G`), `<= 15.0 GiB` FP16 VRAM (`--vram 16G`).
   - Measured: `1019.9s` (`17.0 min`: `482.2s` Stage-2b + `421.5s` eval), peak `5.8G` RSS / `5.6G` anon, `14.40 GiB` PyTorch FP16 VRAM (`21.5G` nvidia-smi peak).
2. **Job 2 (`mlq 31427`) — `v10-Native RC2` unsealed `H1` + `NP500` + `SwapGuard` (`scripts/v10_native/eval_h1_np500_w1.py --use-union-rag --save-per-model`, 7 unique models scored once/panel):**
   - Predicted: `17–19 min` uncontended, `<= 6.5 GiB` anon RSS (`--memory 12G`), `<= 7.0 GiB` FP16 VRAM (`--vram 10G`).
   - Measured: ran cleanly under shared-GPU contention, peak `8.0G` RSS / `7.9G` anon, `3.229 GiB` H1 / `3.073 GiB` NP500 / `6.590 GiB` SwapGuard FP16 VRAM.

---

## 2026-12-02: Measured Results

### 1. Stage-2b `C1PeakFormer v2` for `v19_peakduel_s3` (`mlq 31422`)
- Checkpoint saved: `runs/specuni/v19_peakduel_s3_pf2/ema_stage2b.pt` (reused V4-clean `data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/`).
- Report: `data/tmp/v10_rc2_precheck_20261202/v19_peakduel_s3_pf2/comparison_report.json`.

| Panel / Metric | `v19_peakduel_s3_c1rag` (v3 ref) | `v19_peakduel_s3_pf2` (PF2) | Delta (95% CI) |
|---|---:|---:|---:|
| **W1 `strict_2736` RAG** | 0.50247 (41.08% T1) | **0.50325** (41.23% T1) | +0.00078 [-0.00340, +0.00483] |
| **W1 `disj_1713` RAG** | 0.43107 (34.44% T1) | **0.43264** (34.68% T1) | +0.00157 [-0.00278, +0.00573] |
| **W1 `EnvNP` RAG** | 0.72629 (63.60% T1) | **0.72975** (63.20% T1) | +0.00346 [-0.01819, +0.02448] |
| **W1 `C1_175` RAG** | **0.66452** (57.71% T1) | 0.64790 (54.29% T1) | -0.01662 [-0.04488, +0.01115] |
| **W1 `C2_1420` RAG** | 0.61849 (50.56% T1) | **0.62180** (51.20% T1) | +0.00331 [-0.00243, +0.00901] |
| **W1 `C3_1141` RAG** | 0.33324 (26.73% T1) | **0.33354** (26.82% T1) | +0.00030 [-0.00496, +0.00559] |
| **W1 `truth_IN_ca` RAG** | 0.84521 (77.40% T1) | **0.84530** (77.22% T1) | +0.00010 [-0.01762, +0.01810] |
| **W1 `e180` RAG** | 0.47432 (39.80% T1) | **0.47493** (40.00% T1) | +0.00061 [-0.00217, +0.00364] |
| **NP500-k128 RAG** | **0.64616** | 0.64099 | -0.00517 [-0.01361, +0.00275] |
| **H1-k128 RAG** (note: ref pre-`CE<=0.0` fix) | 0.32228 | 0.31349 | -0.00879 [-0.02454, +0.00531] |
| **H1-k128 NoRAG** (frozen trunk; CE fix effect) | 0.32020 | 0.31281 | -0.00739 [-0.02295, +0.00712] |
| **SwapGuard NP500-k64** | PASS | **0.63149 / 0.09653 / rho 0.12580 PASS** | PASS |

### 2. Unsealed `v10-Native RC2` Ensemble Comparison (`mlq 31427`)
- Config: `main` default `CE<=0.0` sentinel fix + `global_sd` ensembling + `pi_bias=-2.40, w_hm_adv=0.35` + live `C1PeakFormer v2` + `library_gnps 404k` + `SpecEmbed-ANN v1` Union RAG (`--use-union-rag --save-per-model`, FP16, `bq=1` H1/NP500, `bq=4` SwapGuard).
- Invariants verified: `100.0%` coverage (`14,784/14,784` H1, `48,000/48,000` NP500), **`0` NaNs** across all 7 models x 4 heads on both panels, **`0` duplicate `metric_key`s**, **`v4_leak_check=0`** on both `SpecEmbed-ANN v1` Union RAG and `V4-LibrarySidecar`, **100% SwapGuard PASS** on every solo model and ensemble.
- Report: `data/tmp/v10_rc2_precheck_20261202/rc2_ensemble_report.json`, `data/tmp/v10_rc2_precheck_20261202/unsealed_eval/eval_summary.json`.

| Arm | H1 `def` (T1) | H1 `wc2=0` | H1 `NoRAG` | NP500 `def` (T1) | NP500 `wc2=0` | NP500 `NoRAG` | SwapGuard (`right / perm / rho`) | Peak VRAM (`bq=1`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `solo_v21_pf2` | 0.60711 (50.00%) | 0.62011 | **0.64445** | 0.73417 (63.00%) | 0.63521 | 0.73137 | 0.64802 / 0.09741 / 0.12186 PASS | 3.229G |
| `solo_v19_pf2` | 0.59881 (49.35%) | 0.60726 | 0.61399 | 0.72537 (61.60%) | 0.64409 | 0.72942 | 0.63211 / 0.09635 / 0.13512 PASS | 3.093G |
| `solo_v19_c1rag` | 0.60899 (50.65%) | 0.61284 | 0.61395 | 0.73120 (62.40%) | 0.65035 | 0.72940 | 0.63211 / 0.09637 / 0.13512 PASS | 3.093G |
| `solo_d10x_v1_pf2` | 0.59554 (48.70%) | 0.61761 | 0.61193 | 0.73888 (63.80%) | 0.64680 | 0.74756 | 0.65794 / 0.09778 / 0.14472 PASS | 3.092G |
| `solo_d10x_v1_c1rag` | **0.61769** (52.60%) | 0.63392 | 0.61176 | 0.74359 (64.40%) | 0.64936 | **0.74786** | 0.65794 / 0.09782 / 0.14342 PASS | 3.092G |
| `solo_d10x_v3` | 0.61067 (51.30%) | 0.63090 | 0.61295 | **0.75127** (65.40%) | 0.65192 | 0.74086 | 0.65493 / 0.09559 / 0.13162 PASS | 3.092G |
| `solo_v7` | 0.60286 (50.65%) | 0.61849 | 0.61233 | 0.71888 (60.60%) | 0.63270 | 0.71378 | 0.64927 / 0.09635 / 0.12389 PASS | 3.092G |
| **`RC1+Calib`** (`v19c1+d10xv3+d10xv1c1+v7`) | **0.62570** (**53.90%**) | 0.63283 | 0.62978 | **0.75240** (**65.60%**) | 0.65901 | 0.74388 | **0.66472** / 0.09589 / 0.11839 PASS | **3.093G** |
| **`RC2-A`** (`v21pf2+v19pf2+d10xv1pf2+d10xv3`) | 0.60679 (50.00%) | 0.62303 | 0.62864 | 0.74389 (64.00%) | 0.65681 | 0.74086 | 0.65084 / 0.09742 / 0.11243 PASS | 3.229G |
| **`RC2-B`** (`v21pf2+v19pf2+d10xv1pf2+v7`) | 0.61346 (51.30%) | 0.62851 | 0.64094 | 0.73728 (63.20%) | 0.65863 | 0.73843 | 0.66301 / 0.09644 / 0.11472 PASS | 3.229G |
| **`RC2-C`** (`v21pf2+v19pf2+d10xv3+v7`) | 0.61885 (51.95%) | 0.63421 | 0.63987 | 0.74217 (63.80%) | 0.65462 | 0.73666 | 0.66372 / 0.09671 / 0.11348 PASS | 3.229G |
| **`RC2-5m`** (all 5) | 0.61507 (51.95%) | 0.62713 | **0.64160** | 0.74386 (64.20%) | **0.66008** | **0.74450** | 0.66461 / 0.09696 / 0.11472 PASS | 3.229G |
| `RC2-A_v19c1` (swap `v19pf2->v19c1`) | 0.61424 (51.30%) | 0.62828 | 0.62864 | 0.74577 (64.40%) | 0.65852 | 0.74086 | 0.65084 / 0.09743 / 0.11209 PASS | 3.229G |
| `RC2-B_v19c1` (swap `v19pf2->v19c1`) | 0.61830 (51.95%) | 0.63098 | 0.64094 | 0.73876 (63.20%) | 0.65923 | 0.73877 | 0.66301 / 0.09643 / 0.11472 PASS | 3.229G |
| `RC2-C_v19c1` (swap `v19pf2->v19c1`) | 0.62315 (52.60%) | **0.63972** | 0.63987 | 0.74465 (64.00%) | 0.65701 | 0.73666 | 0.66372 / 0.09669 / 0.11348 PASS | 3.229G |

**Paired 5,000-draw family-cluster bootstrap vs `RC1+Calib`:**
- `H1 (154q)`: `RC2-A` `-0.01891` `[-0.03742, -0.00238]` (**SIG LOSS**); `RC2-B` `-0.01224` `[-0.02705, +0.00038]` (NS); `RC2-C` `-0.00685` `[-0.01976, +0.00371]` (NS); `RC2-5m` `-0.01063` `[-0.02329, -0.00094]` (**SIG LOSS**).
- `NP500 (500q)`: `RC2-A` `-0.00850` `[-0.01972, +0.00219]` (NS); `RC2-B` `-0.01511` `[-0.02572, -0.00596]` (**SIG LOSS**); `RC2-C` `-0.01023` `[-0.01919, -0.00211]` (**SIG LOSS**); `RC2-5m` `-0.00853` `[-0.01720, -0.00113]` (**SIG LOSS**).

**T4 Runtime & VRAM Projection (4-model budget):**
- Peak FP16 VRAM at `batch_queries=1`: **`3.09–3.23 GiB`** (`< 4.0 GiB` T4 gate).
- Note on wall time: `mlq 31427` ran under 4-way shared-GPU contention (`15.6–19.9 min` proj 2xT4 400q under contention; uncontended single-model NP500 timing `76–96s` projects **`12.8–15.4 min`** for a 4-model ensemble on 2xT4 400q, matching `v10-Native v3`'s `15.49 min`).

### 3. Root-Cause Diagnosis — Why `pf2` Regressed Live Despite Winning `NoRAG` by `+0.01182`
1. **The trunks are NOT the problem — `v21` is massively stronger in `NoRAG`:**
   - `solo_v21_pf2` hit **`0.64445`** on Zero-CE `H1 NoRAG` (`+0.030` above every other solo model), lifting `RC2-B / RC2-5m` `H1 NoRAG` by **`+0.01182`** over `RC1+Calib` (`0.62978 -> 0.64160`), and `v21pf2+d10xv3+d10xv1c1+v7` beat `RC1+Calib` on `NP500 NoRAG` (`0.74609` vs `0.74388`).
   - `v19_pf2` vs `v19_c1rag` and `d10x_v1_pf2` vs `d10x_v1_c1rag` have **identical `NoRAG` scores** (`0.61399 vs 0.61395`; `0.61193 vs 0.61176`), yet BOTH `pf2` models lost `-0.010` to `-0.022` on H1 RAG and `-0.005` to `-0.006` on NP500 RAG!
2. **Exact failure locus — `pf2` Stage-2b over-trusts `C1PeakFormer v2` under `library_gnps 404k`:**
   - `run_stage2b_pf2.py` trained Stage-2b with aggressive C1 gain (`--c1-gate-scale 24.0 --c1-lr-scale 3.0`) on `s3_fit`'s `108k` `data/library`, where `C1PeakFormer v2` had only `0.30%` FP.
   - Live `--use-union-rag` points `c1_corpus_dir` at **`library_gnps 404k`** (3.7x larger, cross-polarity enabled), yielding **`423` cand-bags on H1** (10.6x more than `h1_k128`'s `40`).
   - Consequently, `pf2` models inject **`+10` to `+21.3` logit nuclear spikes** (`2.5x–5x` the query SD) that are **92–100% FALSE POSITIVES**:
     - `H1 (rag - norag > 10.0)`: `v21_pf2` `1/16` true (**93.8% FP**; `>5`: `1/57` = 98.2% FP), `v19_pf2` `1/13` true (**92.3% FP**; `>5`: `1/53` = 98.1% FP), `d10x_v1_pf2` `0/5` true (**100% FP**), vs `v19_c1rag` `0/5`, `d10x_v1_c1rag` `0/2`, `v7` `0/1`.
     - `NP500 (rag - norag > 10.0, V4-embargoed)`: `v21_pf2` `0/24` (**100% FP**; `>5`: `0/97`), `v19_pf2` `0/16` (**100% FP**; `>5`: `0/87`).
   - In addition, `d10x_v1_pf2` exhibits large negative RAG shifts (`mean=-3.614, sd=2.410, min=-14.199` vs `d10x_v1_c1rag` `mean=-2.458, sd=1.754, min=-11.724`) under `SpecEmbed-ANN v1` Union RAG (`71.7%` SpecEmbed-only donors on H1).
3. **Diagnostic confirmation:** Simply capping `rag - norag <= +4.0` immediately recovers:
   - `RC2-A`: H1 **`+0.01355`** (`0.60679 -> 0.62034`), NP500 **`+0.00569`** (`0.74389 -> 0.74958`)
   - `RC2-B`: H1 **`+0.00812`** (`0.61346 -> 0.62158`), NP500 **`+0.00320`** (`0.73728 -> 0.74049`)
   - `RC2-C`: H1 **`+0.00455`** (`0.61885 -> 0.62340`), NP500 **`+0.00480`** (`0.74217 -> 0.74697`)
   - `RC2-5m`: H1 **`+0.00837`** (`0.61507 -> 0.62344`), NP500 **`+0.00387`** (`0.74386 -> 0.74774`)
   - `RC1+Calib`: H1 `+0.00012` (`0.62582`), NP500 **`+0.00412`** (`0.75240 -> 0.75652`)

### 4. Recommendation for Sealed `H2` Gate
- **DO NOT promote `RC2-A`, `RC2-B`, or `RC2-C` to sealed `H2` yet.** **`RC1+Calib`** (`v19_c1rag + data10x_v3_c1rag + data10x_v1_c1rag + v7_arch_c1_unified_v3` + `global_sd` + `pi_bias=-2.40, w_hm_adv=0.35`) remains the clear unsealed winner (`H1 0.62570`, `NP500 0.75240`, `SwapGuard 0.66472/0.09589/rho 0.11839 PASS`, `3.093G` VRAM).
- **High-leverage follow-ups before `RC2` sealed `H2`:**
  1. **Calibrate / bound C1 readout & `library_gnps 404k` C1 FP rate:** Either recalibrate `C1PeakFormer v2` / `v3` on `library_gnps 404k` (with negative-bag hard-negative mining from 404k), OR train Stage-2b with `c1_gate_scale <= 6–8` (instead of `24.0`) / `SpecEmbed-ANN` Union RAG donors so `v21`'s `+0.01182` H1 NoRAG advantage transfers to RAG instead of losing `-0.037` to 94–100% FP C1 spikes.
  2. **Test `v21_zeroce_peakduel_c1rag` (original `c1rag` Stage-2b) vs `v21_zeroce_peakduel_pf2`** under `library_gnps 404k` + `CE<=0.0` fix, or test bounded `rag - norag` delta / `C1PeakFormer v3` once ready.
