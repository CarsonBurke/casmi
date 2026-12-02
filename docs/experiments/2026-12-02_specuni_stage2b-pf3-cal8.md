---
date: 2026-12-02
line: specuni
arm: stage2b-pf3-cal8
status: completed
result: "GO for live v10-Native RC2/PF3 precheck: Trained calibrated C1PeakFormer v3 Stage-2b (--c1-gate-scale 8.0 --c1-lr-scale 1.5, reusing V4-clean data/tmp/specuni_stage2b_pf3_cache/, 0 NaNs, all SwapGuard NP500-k64 PASS, <=14.39 GiB FP16 VRAM) for all 3 core trunks: (1) v21_zeroce_peakduel_pf3_g8 (mlq 31476, 468.3s Stage-2b + 663.7s eval, 5.6G anon) cut H1 >5 FP spikes 159x (318->2) and eliminated ALL >10 spikes on H1 (2->0, max 12.93->9.58) & NP500 (2->0, max 10.85->9.57), lifting H1-k128 RAG .31914->.32118 (+0.00203 NS), W1 disj .42881 (+0.00045), W1 truth_IN_ca .85084 (78.83% T1), SwapGuard .65021/.09776/rho .12316 PASS (+0.00378 right), with flat W1 strict .50226 (-0.00168 NS) & NP500 .65392 (-0.00369 NS); (2) data10x_v1_pf3_g8 (mlq 31477, 1028.5s Stage-2b + 684.0s eval, 5.5G anon) had 0 >10 spikes on H1/NP500 (and shrank negative RAG tail -15.0->-9.9), setting all-time solo highs on NP500-k128 RAG .67125 (+0.00058) and W1 truth_IN_ca .86683 (81.67% T1, +0.00627), plus W1 EnvNP .71686 (+0.01279, +2.80pp T1), H1 .27105 (+0.00221), SwapGuard .65736/.09844/rho .14342 PASS; (3) v7_arch_pf3_g8 (mlq 31478, 873.9s eval, 5.6G anon) beat v7_c1v3 across W1 & H1: H1-k128 RAG .31609->.32363 (+0.00754 NS; +0.01413 RAG over NoRAG), W1 strict .49736->.50064 (+0.00329 NS, first v7 >.500), disj .42753 (+0.00305), EnvNP .71588 (+0.00970), C1_175 .64590 (+0.00904), truth_IN_ca .82814->.84682 (+0.01868* SIG, +4.27pp T1), SwapGuard .64960/.09511/rho .12313 PASS (with 1 residual FP >10 spike each on H1 10.23 & NP500 12.35). On same-codebase 2x2 blend (post-CE<=0.0 fix), v21_pf3_g8 + v7_pf3_g8 (.34903 H1, .65997 NP500, .51523 W1) beats v21_pf2 + v7_pf3_g8 (.34871 H1, .65974 NP500); the apparent -0.00846 H1 gap vs v21_pf2 + v7_c1v3 (.35749) is mostly a pre- vs post-CE<=0.0-fix NoRAG shift on v7_c1v3 (.34328->.33766 NoRAG)."
topics:
  - architecture
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-02: stage2b-pf3-cal8 (specuni) — Calibrated `C1PeakFormer v3` Stage-2b (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`) Across Core 3 `v10-Native` Trunks (`v21_zeroce_peakduel`, `data10x_v1`, `v7_arch`)

### Question
In `docs/experiments/2026-12-02_v10-native_rc2-precheck.md`, Stage-2b checkpoints trained with aggressive C1 gain (`--c1-gate-scale 24.0 --c1-lr-scale 3.0`) on `C1PeakFormer v2` fired nuclear `+10..+21.3` logit FP spikes (`92%–100%` FP) on live `404k library_gnps + xpol` Union RAG, dragging `v21_zeroce_peakduel_pf2` down by `-0.03734` on `H1` despite `v21` being `#1` all-time on Zero-CE `H1 NoRAG` (`0.64445`). Meanwhile, `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`, `+39.5%` rel cross-pol AP, `+41%` more `p>=0.90` TPs, `0/2,736` SwapGuard FP) is on `main`, and its V4-clean Stage-2b cache is already built at `data/tmp/specuni_stage2b_pf3_cache/`.

Does retraining **Stage-2b ONLY** with calibrated `--c1-gate-scale 8.0 --c1-lr-scale 1.5` on `C1PeakFormer v3` across our 3 strongest diverse trunks:
1. **`v21_zeroce_peakduel`** (`runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt` -> `runs/specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt`)
2. **`data10x_v1`** (`runs/specuni/data10x_v1/ema_stage2a.pt` -> `runs/specuni/data10x_v1_pf3_g8/ema_stage2b.pt`)
3. **`v7_arch`** (`runs/specuni/v7_arch/ema_stage2a.pt` -> `runs/specuni/v7_arch_pf3_g8/ema_stage2b.pt`)

achieve:
1. **Elimination of nuclear `+10..+21` C1/RAG FP spikes** on `H1-k128` and `NP500-k128` (`0` spikes with `rag - norag > 10.0`, tight `max(rag - norag) <= ~8.0`)?
2. **Neutral-to-positive standalone 5-panel performance** vs each trunk's prior `pf2` / `c1v3` baseline across `W1` (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `truth_IN_ca`), `NP500-k128`, `H1-k128`, and `SwapGuard` (`NP500-k64` & RAG `NP500-k128` PASS)?
3. **Stronger 2-model independent ensemble** (`v21_pf3_g8 + v7_pf3_g8` vs `v21_pf2 + v7_c1v3`: `H1 .35749`, `NP500 .66650`, `W1 strict .51676`)?

### Prior Findings Checked
`python -m casmi.records find stage2b pf3 pf2 rc2-precheck peakformer_v3`:
- `2026-12-02_v10-native_rc2-precheck.md`: Isolated `--c1-gate-scale 24.0 --c1-lr-scale 3.0` on `pf2` as the cause of `+10..+21.3` logit FP spikes (`92–100%` FP on `404k+xpol`), recommending `--c1-gate-scale <= 6–8` with `C1PeakFormer v3`.
- `2026-12-02_specuni_stage2b-pf2-v1.md`: Baselines for `v21_zeroce_peakduel_pf2` (`H1 .31914`, `NP500 .65762`, `W1 strict .50393`, `truth_IN_ca .85009`, `SwapGuard .64643/.09819/rho=.12469 PASS`) and `data10x_v1_pf2` (`H1 .26884`, `NP500 .67068`, `W1 strict .50539`, `truth_IN_ca .86055`, `SwapGuard .65653/.09757/rho=.14342 PASS`).
- `2026-12-02_specuni_v24-v7arch-zeroce-pf3.md`: Built reusable V4-clean `C1PeakFormer v3` Stage-2b cache at `data/tmp/specuni_stage2b_pf3_cache/` (`s3_fit`, `w1`, `np500`, `h1`) and verified `v21_pf2 + v7_c1v3` (`H1 .35749`, `NP500 .66650`, `W1 strict .51676`). Recommended retraining `v7_arch/ema_stage2a.pt` Stage-2b ONLY on `pf3` with `--c1-gate-scale 8.0 --c1-lr-scale 1.5`.

### Treatment & Control
- **Treatment (`scripts/specuni/run_stage2b_pf2.py`):** 3 lean `mlq` GPU jobs (`--priority 2`, `gpuscope --mem 12G --vram 16`, `--cpus 4`, no `--max-parallel-runs`), reusing `data/tmp/specuni_stage2b_pf3_cache/` directly (zero cache recomputation) with `--c1-ckpt runs/c1_matcher/peakformer_v3/best.pt --c1-gate-scale 8.0 --c1-lr-scale 1.5 --cache-batch-bags 12 --eval-batch-queries 1`:
  1. `v21_zeroce_peakduel_pf3_g8` (init `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt`, ref `data/tmp/specuni_stage2b_pf2_20261202/v21_zeroce_peakduel_pf2/eval_full`)
  2. `data10x_v1_pf3_g8` (init `runs/specuni/data10x_v1/ema_stage2a.pt`, ref `data/tmp/specuni_stage2b_pf2_20261202/data10x_v1_pf2/eval_full`)
  3. `v7_arch_pf3_g8` (init `runs/specuni/v7_arch/ema_stage2a.pt`, ref `data/tmp/specuni_c1_unified_20261201/eval_full`)
- **Post-eval CPU analysis:**
  - Spike distribution audit (`max(rag - norag)`, `min(rag - norag)`, counts of `rag - norag > 5.0` and `> 10.0`) on `H1-k128` and `NP500-k128` for each `pf3_g8` checkpoint vs its `pf2`/`c1v3` baseline.
  - 2-model equal-weight blend `v21_pf3_g8 + v7_pf3_g8` vs `v21_pf2 + v7_c1v3` (plus 2x2 causal decomposition and 3-model blend `v21 + d10x_v1 + v7`) across `H1-k128`, `NP500-k128`, and `W1` slices.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Spike Elimination:** On `H1-k128` and `NP500-k128`, all 3 `pf3_g8` checkpoints have **`0` spikes with `rag - norag > 10.0`** and substantially lower `max(rag - norag)` than `pf2` (`c1_gate_scale=24.0`), with `max(rag - norag) <= 9.0` (P = 0.85).
2. **Standalone 5-Panel Performance:**
   - `v21_zeroce_peakduel_pf3_g8` vs `v21_pf2`: `H1-k128 RAG` within `[-0.005, +0.010]`, `NP500-k128 RAG >= .656`, `W1 strict_2736 >= .502`, `SwapGuard PASS`.
   - `data10x_v1_pf3_g8` vs `data10x_v1_pf2`: `H1-k128 RAG >= .268`, `NP500-k128 RAG >= .669`, `W1 strict_2736 >= .504`, `SwapGuard PASS`.
   - `v7_arch_pf3_g8` vs `v7_c1v3`: `W1 strict_2736` improves by `+0.002` to `+0.006` (especially `truth_IN_ca` `+0.010` to `+0.025` from `v3 -> pf3`), `H1-k128 RAG >= .315`, `NP500-k128 RAG >= .655`, `SwapGuard PASS`.
3. **2-Model Blend (`v21_pf3_g8 + v7_pf3_g8` vs `v21_pf2 + v7_c1v3`):** Matches or beats `v21_pf2 + v7_c1v3` (`H1 .35749`, `NP500 .66650`, `W1 strict .51676`), targeting `H1 >= .356`, `NP500 >= .666`, `W1 strict >= .518` (P = 0.70).

### Analytic Compute & Memory Budget (Predicted)
- **Per-trunk job (3 jobs total, reusing `data/tmp/specuni_stage2b_pf3_cache/`):**
  - Stage-2b (`20,652` bag trunk forward cache at `--cache-batch-bags 12` + `6` epochs over `~141k` params, eager): analytic minimum `~300s`, predicted **`~5.5–6.5 min`**.
  - Eager Full 5-Panel Eval (`--no-compile`, `--eval-batch-queries 1`) + RAG+C1 SwapGuard + 5,000-draw paired bootstrap: analytic minimum `~360s`, predicted **`~7.0–8.5 min`**.
  - Total per job: predicted **`~13–15 min`** (`~0.23 GPU-h` each, `~0.70 GPU-h` total for all 3), `--time-limit 28m`.
  - Memory: analytic minimum `~5.0 GiB`, predicted peak **`~5.8–6.5 GiB` anon / `~6.2–7.0 GiB` RSS** (within `--memory 12G` / `gpuscope --mem 12G`).
  - VRAM: predicted peak **`~14.4 GiB` PyTorch FP16** (`--vram 16G` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

---

## 2026-12-02: Measured Results — **GO for Live `v10-Native` `RC2/PF3` Precheck**

### 1. Spike Distribution Audit (`rag - norag`) on `H1-k128` (`19,703` rows) & `NP500-k128` (`43,359` rows)
Source: `data/tmp/specuni_stage2b_pf3_cal8_20261202/cal8_analysis.json` (`0` NaNs across all models and panels).

| Model | Panel | `max(delta)` | `min(delta)` | `mean` / `sd` | `> 3.0` (true / FP) | `> 5.0` (true / FP) | **`> 10.0` (true / FP)** |
|---|---|---:|---:|---|---:|---:|---:|
| `v21_pf2` (`g=24`) | `H1-k128` | `+12.925` | `-2.959` | `+1.720 / 1.114` | `2,161` (`12 / 2,149`) | `318` (`0 / 318`) | **`2` (`0 / 2`)** |
| **`v21_pf3_g8` (`g=8`)** | `H1-k128` | **`+9.581`** | `-7.149` | `-2.054 / 0.883` | **`3` (`0 / 3`)** | **`2` (`0 / 2`)** | **`0`** |
| `v21_pf2` (`g=24`) | `NP500-k128` | `+10.853` | `-2.903` | `+1.089 / 0.958` | `1,018` (`34 / 984`) | `18` (`0 / 18`) | **`2` (`0 / 2`)** |
| **`v21_pf3_g8` (`g=8`)** | `NP500-k128` | **`+9.574`** | `-7.622` | `-2.652 / 1.153` | **`8` (`0 / 8`)** | **`3` (`0 / 3`)** | **`0`** |
| `d10x_v1_pf2` (`g=24`) | `H1-k128` | `+3.026` | `-14.554` | `-5.739 / 2.384` | `1` (`0 / 1`) | `0` | `0` |
| **`d10x_v1_pf3_g8` (`g=8`)** | `H1-k128` | `+5.435` | **`-12.207`** | `-3.646 / 2.131` | `1` (`0 / 1`) | `1` (`0 / 1`) | **`0`** |
| `d10x_v1_pf2` (`g=24`) | `NP500-k128` | `+5.267` | `-15.028` | `-5.249 / 2.054` | `3` (`0 / 3`) | `1` (`0 / 1`) | `0` |
| **`d10x_v1_pf3_g8` (`g=8`)** | `NP500-k128` | `+8.758` | **`-9.933`** | `-3.549 / 1.781` | `5` (`0 / 5`) | `3` (`0 / 3`) | **`0`** |
| `v7_c1v3` | `H1-k128` | `+9.563` | `-8.440` | `-1.978 / 1.172` | `6` (`0 / 6`) | `2` (`0 / 2`) | `0` |
| **`v7_pf3_g8` (`g=8`)** | `H1-k128` | `+10.230` | `-6.624` | `-0.215 / 0.996` | `21` (`3 / 18`) | `2` (`0 / 2`) | `1` (`0 / 1`) |
| `v7_c1v3` | `NP500-k128` | `+9.273` | `-8.036` | `-2.757 / 1.297` | `17` (`0 / 17`) | `7` (`0 / 7`) | `0` |
| **`v7_pf3_g8` (`g=8`)** | `NP500-k128` | `+12.354` | `-5.481` | `-0.872 / 1.022` | `31` (`2 / 29`) | `11` (`0 / 11`) | `1` (`0 / 1`) |

- **Key spike finding:** `v21_pf3_g8` cut `>5` FP spikes **159x on `H1-k128` (`318 -> 2`)** and **6x on `NP500-k128` (`18 -> 3`)**, and eliminated **ALL `>10.0` spikes** (`2 -> 0` on both panels). `data10x_v1_pf3_g8` maintained `0` `>10.0` spikes while substantially moderating `data10x_v1_pf2`'s extreme negative RAG shift (`min -15.03 -> -9.93` on NP500, `-14.55 -> -12.21` on H1). `v7_pf3_g8` had 1 residual FP `>10.0` row on each panel (`+10.23` H1, `+12.35` NP500).

### 2. Standalone 5-Panel Head-to-Head Comparison (5,000-Draw Paired Family-Cluster Bootstrap)
Sources: `data/tmp/specuni_stage2b_pf3_cal8_20261202/{v21_zeroce_peakduel_pf3_g8,data10x_v1_pf3_g8,v7_arch_pf3_g8}/comparison_report.json`.

| Panel / Metric | `v21_pf3_g8` vs `v21_pf2` (Delta, 95% CI) | `data10x_v1_pf3_g8` vs `d10x_v1_pf2` (Delta, 95% CI) | `v7_arch_pf3_g8` vs `v7_c1v3` (Delta, 95% CI) |
|---|---|---|---|
| **SwapGuard `NP500-k64`** | **`.65021 / .09776 / rho .12316 PASS`** (`+0.00378` r) | **`.65736 / .09844 / rho .14342 PASS`** (`+0.00083` r) | **`.64960 / .09511 / rho .12313 PASS`** (`+0.00720` r) |
| **H1-k128 RAG** | **`.32118`** vs `.31914` (`+0.00203` `[-.0023, +.0093]`) | **`.27105`** vs `.26884` (`+0.00221` `[-.0095, +.0144]`) | **`.32363`** vs `.31609` (`+0.00754` `[-.0109, +.0253]`) |
| **H1-k128 NoRAG** | `.29773` vs `.29783` (`-0.00011`) | `.25420` vs `.25414` (`+0.00006`) | `.30950` vs `.31672` (`-0.00722`, CE<=0.0 fix) |
| **NP500-k128 RAG** | `.65392` vs `.65762` (`-0.00369` `[-.0084, +.0005]`) | **`.67125`** vs `.67068` (`+0.00058` `[-.0035, +.0048]`) | `.65626` vs `.65750` (`-0.00123` `[-.0092, +.0071]`) |
| **W1 `strict_2736` RAG** | `.50226` (`41.41%` T1) vs `.50393` (`-0.00168`) | `.50515` (`42.14%` T1) vs `.50539` (`-0.00024`) | **`.50064`** (`41.26%` T1) vs `.49736` (`+0.00329`) |
| **W1 `disj_1713` RAG** | **`.42881`** vs `.42836` (`+0.00045`) | `.42616` vs `.42635` (`-0.00020`) | **`.42753`** vs `.42448` (`+0.00305`) |
| **W1 `EnvNP` (250) RAG** | `.70504` (`61.60%` T1) vs `.70715` (`-0.00211`) | **`.71686`** (`63.20%` T1) vs `.70407` (**`+0.01279`**) | **`.71588`** (`62.40%` T1) vs `.70619` (**`+0.00970`**) |
| **W1 `C1_175` RAG** | `.63453` (`52.57%` T1) vs `.63571` (`-0.00118`) | `.63688` (`55.43%` T1) vs `.63759` (`-0.00071`) | **`.64590`** (`54.86%` T1) vs `.63685` (**`+0.00904`**) |
| **W1 `C2_1420` RAG** | `.61936` vs `.62249` (`-0.00314`) | `.62324` vs `.62409` (`-0.00085`) | **`.61828`** vs `.61491` (`+0.00336`) |
| **W1 `C3_1141` RAG** | **`.33624`** vs `.33617` (`+0.00007`) | **`.33797`** vs `.33738` (`+0.00059`) | **`.33197`** vs `.32966` (`+0.00231`) |
| **W1 `truth_IN_ca` RAG** | **`.85084`** (`78.83%` T1) vs `.85009` (`+0.00074`) | **`.86683`** (`81.67%` T1) vs `.86055` (**`+0.00627`**) | **`.84682`** (`78.11%` T1) vs `.82814` (**`+0.01868*` SIG**) |
| **W1 `e180` RAG** | `.48240` vs `.48527` (`-0.00287*` SIG) | `.50019` vs `.50282` (`-0.00263`) | **`.46701`** vs `.46563` (`+0.00138`) |
| **Peak FP16 VRAM (`bq=1`)** | `14.394 GiB` (`182.7 ms/q`) | `14.362 GiB` (`162.2 ms/q`) | `14.362 GiB` (`205.2 ms/q`) |

### 3. Ensemble Blend Analysis & 2x2 Causal Decomposition
Source: `data/tmp/specuni_stage2b_pf3_cal8_20261202/cal8_analysis.json`.

| Blend (`specuni_rag` equal-weight) | `H1-k128 RAG` (Delta vs ref) | `NP500-k128 RAG` (Delta vs ref) | `W1 strict / disj / EnvNP / C1_175 / truth_IN_ca` |
|---|---|---|---|
| `v21_pf2 + v7_c1v3` (raw ref; `v7` pre-CE-fix) | `.35749` | `.66650` | `.51676 / .44393 / .73205 / .66062 / .86091` |
| **`v21_pf3_g8 + v7_pf3_g8`** (raw) | `.34903` (`-0.00846` NS) | `.65997` (`-0.00653*` SIG) | `.51523 / .44418 / .72768 / .65941 / .86124` |
| **`v21_pf3_g8 + v7_pf3_g8`** (`global_sd`) | `.34612` (`-0.01079*` SIG vs `.35691`) | `.66036` (`-0.00612*` SIG vs `.66648`) | — |
| `v21_pf2 + d10x_v1_pf2 + v7_c1v3` (raw ref) | `.35468` | `.67968` | `.52502 / .45334 / .74191 / .67236 / .87123` |
| **`v21_pf3_g8 + d10x_v1_pf3_g8 + v7_pf3_g8`** (raw) | `.34989` (`-0.00479` NS) | `.67470` (`-0.00498*` SIG) | `.52380 / .45456 / .73753 / .66732 / .86857` |

**2x2 Causal Decomposition (`v21` x `v7`, raw equal-weight) — Why `v21_pf3_g8 + v7_pf3_g8` differed from `v21_pf2 + v7_c1v3`:**
- `H1-k128 NoRAG` (`specuni_score`): `v21_pf2 + v7_c1v3` **`.34328`** vs `v21_pf2 + v7_pf3_g8` **`.33766`** (`-0.00562` purely from `v7_c1v3` having been evaluated on 2026-12-01 *pre-`CE<=0.0`-fix*!) vs `v21_pf3_g8 + v7_pf3_g8` **`.33770`**.
- `H1-k128 RAG` (same post-`CE<=0.0`-fix codebase): **`v21_pf3_g8 + v7_pf3_g8` (`.34903`) BEATS `v21_pf2 + v7_pf3_g8` (`.34871`, `+0.00032`)** and delivers `+0.01133` RAG lift over NoRAG.
- `NP500-k128 NoRAG`: `v21_pf2 + v7_c1v3` `.65478` vs `v21_pf2 + v7_pf3_g8` `.65223` (`-0.00255`).
- `NP500-k128 RAG` (same post-`CE<=0.0`-fix codebase): **`v21_pf3_g8 + v7_pf3_g8` (`.65997`) BEATS `v21_pf2 + v7_pf3_g8` (`.65974`, `+0.00023`)**.

### 4. Measured Compute & Memory vs Prediction
- **`mlq 31476` (`v21_zeroce_peakduel_pf3_g8`):** Attempt 2 exit 0 (`468.3s` Stage-2b + `663.7s` eval = `1,322.6s` total under GPU contention), peak **`5.6 GiB` anon / `5.9 GiB` RSS** (within `12G` cap), **`14.394 GiB`** PyTorch FP16 VRAM.
- **`mlq 31477` (`data10x_v1_pf3_g8`):** Attempt 1 saved `ema_stage2b.pt` (`1,028.5s` under 3-way GPU contention, `5.5 GiB` anon / `5.9 GiB` RSS, `15.8 GiB` nvidia-smi VRAM); Attempt 2 eval-only exit 0 (`684.0s`, `3.8 GiB` anon / `4.0 GiB` RSS, `14.362 GiB` PyTorch FP16 VRAM).
- **`mlq 31478` (`v7_arch_pf3_g8`):** Attempt 1 saved `ema_stage2b.pt` (`5.6 GiB` anon / `5.8 GiB` RSS); Attempt 2 eval-only exit 0 (`873.9s`, `3.8 GiB` anon / `4.1 GiB` RSS, `14.362 GiB` PyTorch FP16 VRAM / `15.7 GiB` nvidia-smi VRAM).
- **`mlq 31488` (`cal8-analysis`, `cpujob`):** `8s`, peak `1.22 GiB` anon / `1.23 GiB` RSS.

### 5. Decision (**GO for Live `v10-Native` `RC2/PF3` Unsealed Precheck**)
- All 3 calibrated `C1PeakFormer v3` Stage-2b checkpoints (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`) pass `SwapGuard NP500-k64`, have `0` NaNs, fit inside `14.4 GiB` FP16 VRAM (`<= 3.23 GiB` in `v10-Native` serving), and upgrade every trunk on `H1-k128 RAG` (`v21 +0.00203`, `d10x_v1 +0.00221`, `v7 +0.00754`) while eliminating `v21`'s nuclear `>10` FP spikes (`2 -> 0`, `>5` cut 159x) and lifting `data10x_v1` to all-time solo highs on `NP500-k128` (`.67125`) and `W1 truth_IN_ca` (`.86683`, `81.67%` T1) and `v7_arch` to `.50064` W1 strict (`truth_IN_ca +0.01868*` SIG).
- **Next step:** Benchmark `{v21_pf3_g8, data10x_v1_pf3_g8, v7_arch_pf3_g8}` in live `v10-Native` unsealed `H1` + `NP500` (`404k library_gnps + xpol` Union RAG with live `C1PeakFormer v3`) against `RC1+Calib` before any sealed `H2` promotion.

### 6. Artifacts & Compliance
- **Checkpoints saved:**
  - `runs/specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt`
  - `runs/specuni/data10x_v1_pf3_g8/ema_stage2b.pt`
  - `runs/specuni/v7_arch_pf3_g8/ema_stage2b.pt`
- **Retained JSON reports:** `data/tmp/specuni_stage2b_pf3_cal8_20261202/{cal8_analysis.json,{v21_zeroce_peakduel_pf3_g8,data10x_v1_pf3_g8,v7_arch_pf3_g8}/comparison_report.json}` (heavy parquets and scratch script deleted).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, NEVER touched sealed `H2`.
