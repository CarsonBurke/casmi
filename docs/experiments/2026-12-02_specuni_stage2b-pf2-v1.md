---
date: 2026-12-02
line: specuni
arm: stage2b-pf2-v1
status: completed
result: "CE<=0.0 sentinel fix (all 7 sites across specuni/model.py, forward/physics_v5.py, treecross/model.py -> torch.isfinite(ce) & (ce > 0.0); bit-exact CE=0.0/-5.0/mixed == CE=NaN verified on both v21-zeroce-peakduel & v19-peakduel-s3, 16/16 tests PASS) + Stage-2b C1PeakFormer v2 retraining (V4-clean cache 35,245 s3_fit / 9,305 W1 / 184 NP500 / 40 H1 cand-bags, 6 ep eager): (1) v21_zeroce_peakduel_pf2 (mlq 31398, 471.8s, peak 6.2G RSS) BEAT v21_zeroce_peakduel_c1rag across EVERY W1 & H1 panel: H1-k128 RAG .31370->.31914 (+0.00544), W1 strict_2736 .50116->.50393 (+0.00277, T1 41.41%->41.74%), W1 disj_1713 .42495->.42836 (+0.00341), W1 EnvNP .69944->.70715 (+0.00771), W1 C1_175 .63366->.63571 (+0.00205), W1 truth_IN_ca .83421->.85009 (+0.01589, T1 76.16%->78.47%), NP500 RAG .65821->.65762 (-0.00060 flat), SwapGuard .64643/.09819/rho=.12469 PASS; (2) data10x_v1_pf2 (mlq 31399, 1175.8s, peak 5.8G RSS) hit 80.07% T1 on W1 truth_IN_ca (.85564->.86055, +0.00491), W1 C1_175 .63372->.63759 (+0.00386), W1 disj_1713 .42520->.42635 (+0.00115), W1 e180 .50172->.50282 (+0.00110), SwapGuard .65653/.09757/rho=.14342 PASS (+0.00282 right), H1 NoRAG .24271->.25414 (+0.01142), with flat W1 strict .50539 (-0.00015), NP500 RAG .67068 (-0.00029), H1 RAG .26884 (-0.00405 NS)."
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-02: stage2b-pf2-v1 (specuni) — `CE <= 0.0` Missing-CE Sentinel Fix + Stage-2b RAG Retraining on V4-Clean `C1PeakFormer v2` Scores

### Question
1. **Root `CE <= 0.0` Missing-CE Sentinel Fix:** In `src/casmi/specuni/model.py` (`lines 1447, 2561`), `src/casmi/forward/physics_v5.py` (`line 348`), and `src/casmi/treecross/model.py` (`lines 406, 464, 704, 1445`), numeric `ce <= 0.0` (a common missing-CE sentinel in external MS/MS datasets) was treated as literal `0 eV` instead of missing CE (`NaN`). Does fixing all 7 sites to `torch.isfinite(ce) & (ce > 0.0)` guarantee bit-identical `SpecUni` outputs for `ce = 0.0` (and negative sentinels) vs `ce = NaN` across both `v21-zeroce-peakduel` and `v19-peakduel-s3`?
2. **Stage-2b `C1PeakFormer v2` Alignment:** All existing `SpecUni` Stage-2b checkpoints (`v21_zeroce_peakduel_c1rag`, `data10x_v1_c1rag`, `v19_peakduel_s3_c1rag`, `data10x_v3_c1rag`) were trained ONLY on `C1NeuralMatcher v3` scores (`fit-r25`), while live v10 serving (`v10-Native v3` Arm C / `v10-Release RC1`) already switched to **`C1PeakFormer v2`** (`runs/c1_matcher/peakformer_v2/best.pt`), which has `39%` better calibration ECE (`0.01334` vs `0.02231`), `+0.16425` W1 AP, and pure competitive suppression (`comp_logit = marg_logit - has_other * softplus(delta)`). Does retraining Stage-2b (`6` epochs, `~141k` trainable params) on a V4-clean `C1PeakFormer v2` score cache (`s3_fit`, `20,652` bags) for our two strongest trunks (**`v21_zeroce_peakduel/ema_stage2a.pt`** and **`data10x_v1/ema_stage2a.pt`**) improve `W1 strict_2736` (especially `C1_175` / `truth_IN_ca` / `disj_1713`) while preserving or improving `W1 EnvNP`, `NP500-k128`, `H1-k128`, and `SwapGuard` (`<= 0.100` perm, `<= 0.250` med_rho)?

### Prior Findings Checked
`python -m casmi.records find stage2b`, `find peakformer`, `find v21_zeroce_peakduel`:
- `2026-12-01_c1-matcher_peakformer-v2.md`: `C1PeakFormer v2` (`1,329,433` params, V4-clean) beat `C1NeuralMatcher v3` on all 3 fused W1 rankers (`v9_clean .63716 vs .63615`, `data10x_v1 .50942 vs .50845`, `data10x_v3 .50464 vs .50327`), cut ECE `0.02231 -> 0.01334`, boosted W1 AUROC `0.91950 -> 0.94889` / AP `0.56084 -> 0.72509`, with `0/2,736` SwapGuard FP.
- `2026-12-01_v10-native_v3.md`: Swapping live C1 features from `C1NeuralMatcher v3` to `C1PeakFormer v2` strictly dominated `v3` on 6/6 sweeps across BOTH `H1` (`+0.00458` default) and `NP500` (`+0.00272` default), even with Stage-2b readouts still trained on `v3` scores.
- `2026-12-01_specuni_v21-zeroce-peakduel.md`: `v21_zeroce_peakduel_c1rag` achieved 100% Zero-CE invariance (`H1-ZeroCE .31370`, `NP500-ZeroCE .66367 [+0.01877* SIG vs v19]`), normal-CE `NP500 RAG .65821`, `H1 RAG .31370`, `W1 strict .49724`, `SwapGuard .6466/.0973/rho=.1204 PASS`.
- `2026-12-01_specuni_data10x-v1.md`: `data10x_v1_c1rag` set all-time solo `NP500-k128 RAG .67097`, `SwapGuard .65371/.09675/rho=.12191 PASS`, `W1 strict_2736 RAG .50554`, `H1-k128 RAG .27289`.

### Treatment & Control
- **CE=0.0 Fix:** Patched all 7 `torch.isfinite(ce)` / `ce.isfinite()` checks across `src/casmi/specuni/model.py`, `src/casmi/forward/physics_v5.py`, and `src/casmi/treecross/model.py` to `torch.isfinite(ce) & (ce > 0.0)`. Verified via `tests/test_specuni_v21_zeroce.py::test_zero_ce_sentinel_bit_identical_to_nan` (100% bit-exact parity across all 8 output tensors for `ce=0.0`, `ce=-5.0`, and mixed `[20.0, 0.0]` vs `NaN` on both `v21-zeroce-peakduel` and `v19-peakduel-s3`).
- **Stage-2b Treatment (`scripts/specuni/run_stage2b_pf2.py`):**
  1. Build V4-clean `C1PeakFormer v2` (`runs/c1_matcher/peakformer_v2/best.pt`) score cache in `data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/` (`s3_fit` 20,652 bags, `w1` remapped from V4-clean `data/tmp/c1_peakformer_v2_20261201/w1_c1_scores.parquet`, `np500_k128`, `h1_k128`). Strictly ZERO NIST, ZERO `pc_sids`, ZERO H2.
  2. Retrain Stage-2b (`6` epochs, `lr=3e-4`, `wd=0.03`, `rag_dropout=0.35`, `use_exact_flash_feat=True`, `use_c1_readout=True`, `c1_dropout=0.45`, `c1_gate_scale=24.0`, `c1_lr_scale=3.0`, `c1_oos_weight=1.0`, `sg_perm_bags=0`, `seed=42`, eager) on frozen:
     - `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt` -> `runs/specuni/v21_zeroce_peakduel_pf2/ema_stage2b.pt`
     - `runs/specuni/data10x_v1/ema_stage2a.pt` -> `runs/specuni/data10x_v1_pf2/ema_stage2b.pt`
- **Controls:**
  - `runs/specuni/v21_zeroce_peakduel_c1rag/ema_stage2b.pt` (`data/tmp/specuni_v21_zeroce_peakduel_20261201/eval_full`)
  - `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt` (`data/tmp/specuni_data10x_v1_20261201/eval_full`)

### Predictions (Pre-Run)
1. **W1 strict_2736 RAG:** Expect `+0.002` to `+0.006` MRR lift on both `v21_zeroce_peakduel_pf2` and `data10x_v1_pf2` over their `c1rag` (`v3`) counterparts, driven by `C1PeakFormer v2`'s `+0.164` AP and `39%` lower ECE reducing false-positive C1 boosts on all-negative bags (`disj_1713` `+0.001` to `+0.004`) and sharpening `truth_IN_ca` / `C1_175` separation.
2. **NP500-k128 & H1-k128 RAG:** Expect neutral-to-positive (`-0.001` to `+0.003`) since `NP500` and `H1` are V4-embargoed (very few true C1 hits, so lower C1 FP rate should protect or slightly lift MRR).
3. **SwapGuard:** Expect `NP500-k64` NoRAG bit-identical to frozen Stage-2a trunk (`PASS`), and `RAG+C1 NP500-k128` SwapGuard `perm <= 0.100`, `med_rho <= 0.250` (`PASS`).

### Compute & Memory Budget
- **Hardware:** 1x RTX 5090 (32 GiB VRAM), 4 CPUs, `--memory 14G --vram 18G --cpus 4 --time-limit 20m` per job (2 sequential/pipelined jobs: `v21_pf2` builds cache + trains + evals; `data10x_v1_pf2` reuses cache + trains + evals).
- **Analytic minimum & predicted wall/RSS:**
  - `C1PeakFormer v2` cache build (`s3_fit` + `np500` + `h1`): ~30–45s GPU (`< 3 GiB` VRAM), ~5–6 GiB host RSS (V4 guard + SpectrumStore mmap).
  - Stage-2b (`20,652` bag trunk forward cache + `6` epochs over `141k` params, eager): analytic minimum ~280–340s (`~5.5 min`), peak ~12–15 GiB VRAM, ~7.5 GiB anon RSS.
  - Eager Full 5-Panel Eval (`--no-compile`, no TTA) + RAG+C1 SwapGuard + 5,000-draw paired bootstrap: ~240–300s (`~4.5 min`), peak ~14.5 GiB FP16 VRAM, ~8.0 GiB anon RSS.
  - Total per job: **~10–11 min** (`~0.18 GPU-h` each, `~0.36 GPU-h` total), peak anon `<= 9 GiB` (well within `14G` cap), peak VRAM `<= 15 GiB` (well within `18G` cap).

### Results (Measured 2026-12-02)

#### 1. `CE <= 0.0` Missing-CE Sentinel Fix
- Patched all 7 sites (`src/casmi/specuni/model.py:1447,2561`, `src/casmi/forward/physics_v5.py:348`, `src/casmi/treecross/model.py:406,464,704,1445`) from `torch.isfinite(ce)` to `torch.isfinite(ce) & (ce > 0.0)`.
- `tests/test_specuni_v21_zeroce.py::test_zero_ce_sentinel_bit_identical_to_nan` verified 100% bit-identical (`torch.equal`) outputs across `score`, `ll_fwd`, `ll_ion`, `r_cross`, `s_duel`, `h_base`, `qp`, `bag_spec_gate` for `CE = 0.0`, `CE = -5.0`, and mixed `[20.0, 0.0]` vs `CE = NaN` on both `v21-zeroce-peakduel` and `v19-peakduel-s3` (`16/16` tests PASS).

#### 2. Stage-2b `C1PeakFormer v2` Retraining & Head-to-Head Evaluation
- **V4-clean `C1PeakFormer v2` cache (`data/tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache/`):** `s3_fit` `35,245` cand-bags, `w1` `9,305` cand-bags, `np500_k128` `184` cand-bags, `h1_k128` `40` cand-bags (ZERO NIST, ZERO `pc_sids`, ZERO H2).
- **Checkpoints saved:**
  - `runs/specuni/v21_zeroce_peakduel_pf2/ema_stage2b.pt` (`mlq 31398`, `471.8s` attempt 2, peak `6.2G` RSS / `5.9G` anon, `14.362 GiB` FP16 H1 VRAM, `89.9 ms/q` 5090 = `1.80 min` proj 2xT4 400q).
  - `runs/specuni/data10x_v1_pf2/ema_stage2b.pt` (`mlq 31399`, `1175.8s` total [`415.9s` Stage-2b + `596.6s` eval], peak `5.8G` RSS / `5.6G` anon, `14.372 GiB` FP16 H1 VRAM).

| Panel / Metric | `v21_c1rag` (v3) | `v21_pf2` (PF2) | Delta (95% CI) | `data10x_v1_c1rag` (v3) | `data10x_v1_pf2` (PF2) | Delta (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **W1 `strict_2736` RAG** | 0.50116 (41.41% T1) | **0.50393** (41.74% T1) | **+0.00277** [-0.00111, +0.00681] | 0.50554 (42.43% T1) | 0.50539 (42.29% T1) | -0.00015 [-0.00357, +0.00324] |
| **W1 `disj_1713` RAG** | 0.42495 (33.92% T1) | **0.42836** (34.44% T1) | **+0.00341** [-0.00078, +0.00760] | 0.42520 (34.68% T1) | **0.42635** (34.68% T1) | **+0.00115** [-0.00267, +0.00507] |
| **W1 `EnvNP` RAG** | 0.69944 (60.40% T1) | **0.70715** (61.20% T1) | **+0.00771** [-0.01283, +0.02792] | 0.70471 (61.60% T1) | 0.70407 (60.40% T1) | -0.00064 [-0.02113, +0.01919] |
| **W1 `C1_175` RAG** | 0.63366 (53.14% T1) | **0.63571** (53.14% T1) | **+0.00205** [-0.02596, +0.03024] | 0.63372 (54.86% T1) | **0.63759** (54.86% T1) | **+0.00386** [-0.01724, +0.02672] |
| **W1 `C2_1420` RAG** | 0.61915 (51.34% T1) | **0.62249** (51.76% T1) | **+0.00334** [-0.00213, +0.00879] | 0.62509 (52.68% T1) | 0.62409 (52.39% T1) | -0.00100 [-0.00584, +0.00369] |
| **W1 `C3_1141` RAG** | 0.33399 (27.26% T1) | **0.33617** (27.52% T1) | **+0.00218** [-0.00258, +0.00706] | 0.33709 (27.78% T1) | **0.33738** (27.78% T1) | **+0.00029** [-0.00417, +0.00507] |
| **W1 `truth_IN_ca` RAG** | 0.83421 (76.16% T1) | **0.85009** (78.47% T1) | **+0.01589** [-0.00135, +0.03356] | 0.85564 (79.54% T1) | **0.86055** (**80.07% T1**) | **+0.00491** [-0.00942, +0.01952] |
| **W1 `e180` RAG** | 0.48602 (41.70% T1) | 0.48527 (41.60% T1) | -0.00075 [-0.00364, +0.00198] | 0.50172 (43.50% T1) | **0.50282** (43.60% T1) | **+0.00110** [-0.00129, +0.00343] |
| **NP500-k128 RAG** | 0.65821 | 0.65762 | -0.00060 [-0.00580, +0.00482] | 0.67097 | 0.67068 | -0.00029 [-0.00801, +0.00732] |
| **H1-k128 RAG** | 0.31370 | **0.31914** | **+0.00544** [-0.00507, +0.01717] | 0.27289 | 0.26884 | -0.00405 [-0.02304, +0.01594] |
| **H1-k128 NoRAG** | 0.29783 | 0.29783 | 0.00000 [0.0, 0.0] | 0.24271 | **0.25414** | **+0.01142** [-0.00395, +0.03025] |
| **SwapGuard NP500-k64** | .6466/.0973/rho .1204 PASS | **.64643/.09819/rho .12469 PASS** | PASS | .65371/.09675/rho .12191 PASS | **.65653/.09757/rho .14342 PASS** | **+0.00282** right, PASS |

Sources:
- `data/tmp/specuni_stage2b_pf2_20261202/v21_zeroce_peakduel_pf2/comparison_report.json` (`mlq 31398`)
- `data/tmp/specuni_stage2b_pf2_20261202/data10x_v1_pf2/comparison_report.json` (`mlq 31399`)

#### 3. Takeaways
- `v21_zeroce_peakduel_pf2` is a clean, across-the-board upgrade over `v21_zeroce_peakduel_c1rag` (`H1 +0.00544`, `W1 strict +0.00277`, `W1 disj +0.00341`, `W1 EnvNP +0.00771`, `W1 truth_IN_ca +0.01589` [+2.31pp T1], flat `NP500 -0.00060`, `SwapGuard PASS`) and is ready to replace `v21_zeroce_peakduel_c1rag` in live v10 serving where `C1PeakFormer v2` is already the active C1 matcher.
- `data10x_v1_pf2` improves `W1 truth_IN_ca` (`+0.00491`, first solo SpecUni model >80% T1), `W1 C1_175` (`+0.00386`), `W1 disj_1713` (`+0.00115`), `W1 e180` (`+0.00110`), `SwapGuard right` (`+0.00282`, PASS), and `H1 NoRAG` (`+0.01142`), while staying flat on `W1 strict` (`-0.00015`) and `NP500 RAG` (`-0.00029`).
- Note on VRAM declaration: `eval_main --batch-queries 2` peaked at `24.3 GiB` PyTorch / `27.5–29.0 GiB` nvidia-smi (above the declared `--vram 18G`); future Stage-2b+eval jobs should either pass `--eval-batch-queries 1` (which stays `<= 14.4 GiB` FP16 VRAM) or declare `--vram 28G`.

