---
date: 2026-12-02
line: v10-native
arm: rc2-final-sel
status: completed
result: "HARDENED v10-NATIVE PIPELINE & FINALIST SELECTION (mlq 31493, 8 checkpoints scored once/panel on unsealed H1 154q Zero-CE + NP500 500q V4-embargoed + SwapGuard NP500-k64 under data/library_open_v2 406k + SpecEmbed-ANN v2 + C1PeakFormer v3 + ana_tan Flash32 + batch_queries=2 + sort_by_cands + bounded prepacked_cache [899.6 MiB peak] + global_sd + pi_bias=-2.40/w_hm_adv=0.35; 0 NaNs, 100.0% cov, 0 dup mkeys, v4_leak_check=0, peak FP16 VRAM 3.157-3.207 GiB [<5G T4 gate even for 46M d=384 v23], 8.21 GB peak anon RSS, 100% SwapGuard PASS, 4-model proj 2xT4 400q 11.77-12.08 min / 5-model 14.91-15.01 min): (1) Among the 6 pre-registered arms at main defaults, NO v21_pf3_g8 4-model arm beat RC1+Calib-orig (H1 0.62008 [52.60% T1, NoRAG 0.63542] / NP500 0.75111 [65.80% T1, NoRAG 0.74609] / SG 0.66805/0.09640/rho 0.1197 PASS) or RC1+Calib(pf3) (H1 0.61926 / NP500 0.74984): RC2-Core4 (0.60903 / 0.74275), RC2-NoV23 (0.61078 / 0.74747 despite #1 all-time NP500 NoRAG 0.75398), RC2-V19 (0.62444 / 0.74171* SIG LOSS -0.00940), RC2-V23-V19 (0.61861 / 0.74184), while RC2-5m tied (0.62027 / 0.74848, 14.96m 2xT4). (2) Across all 6 finalists, ONLY Alt4-V23-D10x1-V7-D10x3 (data10x_v1_pf3_g8 + v7_arch_pf3_g8 + v23_scale384_zeroce_pf3 + data10x_v3_c1rag, 11.91m 2xT4, 3.207G VRAM, SG 0.66257/0.09500/rho 0.1540 PASS) beat BOTH RC1+Calib-orig and RC1+Calib(pf3) on BOTH H1 (0.62532 [53.90% T1], +0.00524 NS vs orig; cap5 0.62670) and NP500 (0.75123 [65.60% T1], #1 of all 22 combos, +0.00012 NS vs orig; cap5 0.75494, cap4 0.75543), with 5-model Alt5-NoV21 (+v19_c1rag: H1 0.62578 / NP500 0.74947 / SG rho 0.1274 PASS / 14.91m 2xT4) and RC2-5m-V19 (H1 0.63025 [54.55% T1] / NP500 0.74563 / cap4 0.63735/0.75205 / 15.01m) as runners-up. (3) Root cause of v21_pf3_g8 H1 RAG collapse (-0.03122: 0.63775 NoRAG -> 0.60653 RAG despite cutting >10 spikes 8x [16->2 H1, 24->7 NP500] and cap4 recovering only +0.00089): under SpecEmbed-ANN v2 cross-mass donors, v21 lib_readout outputs noisy negative shifts (mean=-1.73, min=-7.06) inflating within-query std(specuni_rag) 1.14-1.39x and collapsing Rank-1 z_su margin (e.g. qid=123: pure-SpecUni rk 1->1, z_margin 3.57->0.53) so c2 overturns truth; meanwhile v23_d384 still fires 16 H1 / 31 NP500 >10 FP spikes (max +26.97, cap4 +0.01037 H1 / +0.01320 NP500) and ana_tan hurt 8/9 ensembles on H1 (-0.0018..-0.0135)."
topics:
  - kaggle-serving
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
---

## 2026-12-02: rc2-final-sel (v10-native) — Unsealed `v10-RC2-Final` Finalist Selection (`library_open_v2` + `SpecEmbed-ANN v2` + `C1PeakFormer v3` + `ana_tan` + `pf3_g8` + `v23 d=384`)

### Question
On the newly hardened `main` `v10-Native` serving pipeline — **`data/library_open_v2`** (`406,198` Zero-NIST HR keys), **`SpecEmbed-ANN v2`** Union RAG (`runs/analogs/specembed_ann_v2/best.pt` + `data/cache/specembed_ann_v2_library_open_v2/`), **`C1PeakFormer v3`** (`runs/c1_matcher/peakformer_v3/best.pt`), **`ana_tan`** (`Flash32` hinge `t_min=0.30, w_ana_tan=0.15`), **`batch_queries=2` + `sort_by_cands=True` + bounded `prepacked_cache` + `global_sd` + `pi_bias=-2.40, w_hm_adv=0.35`** — which single ensemble from our 6 finalist checkpoints (scored once per panel alongside the 2 legacy `RC1` checkpoints for exact same-pipeline decomposition) dominates on **unsealed `H1` (`154q` Zero-CE)**, **`NP500` (`500q`, V4-embargoed)**, and **`SwapGuard` (`NP500-k64`)** (ZERO sealed `H2` access; ZERO NIST; ZERO `pc_sids`; ZERO LightGBM/`s2`/`e0`/`Fwd`) and should advance to the ONE-SHOT sealed `H2` gate?

**Checkpoints scored once per panel (`--save-per-model`, FP16, `batch_queries=2`):**
1. `runs/specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt` (`33.52M`, `d_cross=256`, `ABC`, `g=8.0`)
2. `runs/specuni/data10x_v1_pf3_g8/ema_stage2b.pt` (`33.22M`, `d_cross=256`, `ABC`, `g=8.0`)
3. `runs/specuni/v7_arch_pf3_g8/ema_stage2b.pt` (`33.22M`, `d_cross=256`, `raw`, `g=8.0`)
4. `runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt` (`46.13M`, `d_cross=384`, `ABC`, `g=8.0`)
5. `runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt` (`33.49M`, `d_cross=256`, `ABC`, `g=24.0`)
6. `runs/specuni/data10x_v3_c1rag/ema_stage2b.pt` (`33.22M`, `d_cross=256`, `ABC`, `g=24.0`)
7. `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt` (`33.22M`, `d_cross=256`, `ABC`, `g=24.0`, exact legacy `RC1+Calib` reference)
8. `runs/specuni/v7_arch_c1_unified_v3/ema_stage2b.pt` (`33.22M`, `d_cross=256`, `raw`, `g=24.0`, exact legacy `RC1+Calib` reference)

**Candidate Ensembles Evaluated (Zero Hyperparameter Overfit — `main` defaults, plus `rag_delta_cap=4.0` diagnostic only):**
- `RC1+Calib-orig` (`v19_c1rag + d10x_v3 + d10x_v1_c1rag + v7_c1v3`, exact incumbent roster on new pipeline; old pipeline ref `0.62570 H1 / 0.75240 NP500`)
- `RC1+Calib` (`v19_c1rag + d10x_v3 + d10x_v1_pf3_g8 + v7_pf3_g8`)
- `RC2-Core4` (`v21_pf3_g8 + d10x_v1_pf3_g8 + v7_pf3_g8 + v23_d384`)
- `RC2-NoV23` (`v21_pf3_g8 + d10x_v1_pf3_g8 + v7_pf3_g8 + d10x_v3`)
- `RC2-V19` (`v21_pf3_g8 + d10x_v1_pf3_g8 + v7_pf3_g8 + v19_c1rag`)
- `RC2-V23-V19` (`v21_pf3_g8 + v23_d384 + v7_pf3_g8 + v19_c1rag`)
- `RC2-5m` (`v21_pf3_g8 + d10x_v1_pf3_g8 + v7_pf3_g8 + v23_d384 + d10x_v3`, 5-model T4 budget diagnostic)

### Prior Findings Checked
`python -m casmi.records find RC1`, `find specembed_ann_v2`, `find pf3_g8`, `find reflib-open-v2`:
- `2026-12-02_v10-native_rc2-precheck.md`: `RC1+Calib` (`0.62570 H1 / 0.75240 NP500 / SG 0.66472/0.09589/rho 0.11839 PASS`) beat `pf2` (`g=24.0`) arms because `pf2` fired 92–100% FP `+10..+21.3` C1/RAG spikes under 404k Union RAG (`v21_pf2` 16 `>10` spikes on H1, 24 on NP500), collapsing `v21_pf2` H1 RAG by `-0.03734` despite `#1` all-time Zero-CE H1 NoRAG (`0.64445`).
- `2026-12-02_specuni_stage2b-pf3-cal8.md`: Calibrated `C1PeakFormer v3` Stage-2b (`g=8.0, lr=1.5x`) eliminated `>10` spikes on `v21_pf3_g8` (`0` on H1/NP500-k128) and `d10x_v1_pf3_g8` (`0`), while lifting `v7_pf3_g8` (`H1 +0.00754`, `W1 strict .50064`).
- `2026-12-02_analogs_specembed-ann-v2.md`: Mass-invariant `SpecEmbed-ANN v2` eliminated `v1`'s exact-mass shortcut (`same-mass 93% -> 2.6%`) and beat FlashEntropySearch on pure-analog structural quality across all 3 panels while keeping Flash32 for `ana_tan`.
- `2026-12-02_analogs_reflib-open-v2.md`: Zero-NIST `data/library_open_v2` (`406,198` HR keys) lifted W1 C1 recall `+15` with `0.00%` SwapGuard FP.

### Predictions (Pre-Run)
1. **Spike Elimination:** Under `C1PeakFormer v3` + `g=8.0` + `SpecEmbed-ANN v2`, `v21_pf3_g8`, `d10x_v1_pf3_g8`, `v7_pf3_g8`, and `v23_d384` should drop `rag - norag > 10` spikes from `16–24` (`pf2`) to `<= 2` per panel, preserving `v21`'s massive Zero-CE H1 advantage (`solo_v21_pf3_g8` H1 RAG `>= 0.630`, lifting `RC2` H1 `>= 0.635–0.648`, `+0.010` to `+0.022` over old `RC1+Calib 0.62570`).
2. **NP500 & SwapGuard:** `RC2-NoV23`, `RC2-Core4`, and `RC2-5m` should match or beat `RC1+Calib` on `NP500` (`>= 0.753–0.760` with `ana_tan` + `pf3_g8` + `SpecEmbed-ANN v2`) and pass `SwapGuard` (`perm <= 0.100`, `med_rho <= 0.250`, `right >= 0.663`).
3. **Invariants & T4 Budget:** `0` NaNs, `100.0%` coverage, `0` duplicate `metric_key`s, `v4_leak_check=0`, peak FP16 VRAM `< 5.0 GiB` at `batch_queries=2` (even for `46M d=384` `v23`), and projected 400q 2xT4 Stage-2 wall time `<= 14 min` for 4-model arms (thanks to `batch_queries=2 + sort_by_cands + prepacked_cache`).

### Compute & Memory Budget
- **GPU Eval (`eval_h1_np500_w1.py --use-union-rag --specembed-v2 --batch-queries 2 --save-per-model`, 8 checkpoints scored once/panel on H1 + NP500 + SwapGuard):**
  - Analytic minimum / predicted GPU wall time on RTX 5090: `~14–17 min` uncontended (`~0.25 GPU-h`), `~20–26 min` under 2-way GPU sharing (`--time-limit 35m`).
  - Predicted peak anon RSS: `~6.5–8.5 GiB` (minimum resident `~4.5 GiB`; `--mem 12G` cap).
  - Predicted peak FP16 VRAM at `batch_queries=2`: `3.5–4.8 GiB` (`< 5.0 GiB` gate; `--vram 8` declaration).
- **Post-hoc Ensemble & 5,000-Draw Paired Family-Cluster Bootstrap (`analyze_rc2_final_sel.py`):**
  - CPU-only over saved `per_model.npz` + `scored_slate.parquet`: `< 30 s` wall, `< 1.5 GiB` RSS.

---

## 2026-12-02: Measured Results

### 1. Hardware, Invariants & Pipeline Telemetry (`mlq 31493`, `cpujob` `mlq 31502`/`31503`)
- **CLI Plumbing & Unit Test:** Added `--specembed-v2`, `batch_queries=2` default (including SwapGuard), and `ana_c2`/`prepacked_cache_peak_mib` telemetry to `scripts/v10_native/eval_h1_np500_w1.py` with unit test `test_eval_h1_np500_w1_specembed_v2_cli_plumbing` in `tests/test_v10_native.py` (`11/11` PASS in `5.07 s`).
- **GPU Run (`mlq 31493`):** `2933.36 s` total wall (H1 ran under 3-way GPU sharing `565.96 s` SpecUni; NP500 ran uncontended `595.65 s` SpecUni = `72.7–77.4 s/model`; SwapGuard `473.26 s`), peak anon RSS **`8.21 GB`** (inside `6.5–8.5 GiB` prediction; `11.41 GB` total RSS with page cache), **`899.57 MiB`** peak `prepacked_cache` (strictly `< 900 MiB` cap).
- **Hard Invariants (100% PASS):**
  - **`0` NaNs / non-finite** across all 8 checkpoints x 4 heads (`rag`, `norag`, `fwd`, `p_absent`) on `H1`, `NP500`, and `SwapGuard` (`table` + `table_perm`).
  - **`100.0%` coverage** (`14,784/14,784` H1, `48,000/48,000` NP500).
  - **`0` duplicate `metric_key`s** across every solo model and ensemble arm.
  - **`v4_leak_check = 0`** on BOTH `SpecEmbed-ANN v2` Union RAG (`406,198` HR keys of `data/library_open_v2`; H1 `2,865` SE-only / `1,832` FL-only / `231` both; NP500 `8,794` SE-only / `6,214` FL-only / `856` both) and `V4-LibrarySidecar` (`11,961` V4-clean hits).
  - **Peak FP16 VRAM at `batch_queries=2`:** **`3.198 GiB`** H1 / **`3.207 GiB`** NP500 / **`2.857 GiB`** SwapGuard — **`v23_scale384_zeroce_pf3` (`46.13M d=384`) peaked at `3.207 GiB`**, comfortably under the `< 5.0 GiB` T4 gate!
  - **Projected 400q 2xT4 Stage-2 FP16 wall time (from uncontended NP500 500q):** **`11.77–12.08 min`** for 4-model arms (`v23` adds only `+0.18 min` over `33M`), **`14.91–15.01 min`** for 5-model arms.
- **Reports:** `data/tmp/v10_rc2_final_sel_20261202/rc2_final_sel_report.json`, `data/tmp/v10_rc2_final_sel_20261202/unsealed_eval/eval_summary.json`.

### 2. Solo Models & Candidate Ensembles (`main` defaults; ZERO sealed `H2`)

| Arm | H1 `def` (T1) | H1 `NoRAG` | H1 `no_ana` | H1 `cap4` / `cap5` | NP500 `def` (T1) | NP500 `NoRAG` | NP500 `cap4` / `cap5` | SwapGuard (`right / perm / rho`) | VRAM (`bq=2`) | 2xT4 (NP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `solo_v21_pf3_g8` | 0.60653 (50.00%) | **0.63775** | 0.61198 | 0.60742 / — | 0.73251 (62.80%) | 0.73513 | 0.73401 / — | 0.64908 / 0.09806 / 0.1259 PASS | 3.198G | 3.05m |
| `solo_d10x_v1_pf3_g8` | 0.60940 (51.95%) | 0.61883 | 0.60965 | 0.60998 / — | 0.74409 (64.60%) | **0.75289** | 0.74479 / — | 0.65885 / 0.09845 / 0.1423 PASS | 3.157G | 2.92m |
| `solo_v7_pf3_g8` | 0.60162 (50.65%) | 0.60784 | 0.59956 | 0.60551 / — | 0.72037 (61.20%) | 0.72126 | 0.72546 / — | 0.65061 / 0.09596 / 0.1239 PASS | 3.157G | 2.94m |
| `solo_v23_d384` (`46M`) | 0.61075 (50.65%) | 0.60928 | 0.60829 | 0.62112 / — | 0.72433 (61.00%) | 0.71576 | 0.73753 / — | 0.64408 / 0.09713 / 0.1641 PASS | 3.207G | 3.10m |
| `solo_v19_c1rag` | **0.61666** (51.95%) | 0.61592 | 0.61925 | **0.62181** / — | 0.73315 (63.00%) | 0.73315 | 0.73818 / — | 0.63343 / 0.09628 / 0.1258 PASS | 3.158G | 3.00m |
| `solo_d10x_v3` | 0.61020 (51.95%) | 0.61619 | 0.61362 | 0.61783 / — | **0.74570** (64.60%) | 0.74181 | **0.75077** / — | 0.65709 / 0.09629 / 0.1362 PASS | 3.157G | 2.95m |
| `solo_d10x_v1_c1rag` (ref) | 0.61288 (51.95%) | 0.61878 | 0.61097 | 0.61342 / — | 0.74476 (64.60%) | 0.75288 | 0.74576 / — | 0.65885 / 0.09837 / 0.1423 PASS | 3.157G | 2.91m |
| `solo_v7_c1v3` (ref) | 0.60794 (51.30%) | 0.60843 | 0.60644 | 0.60794 / — | 0.72315 (61.60%) | 0.72122 | 0.72290 / — | 0.65061 / 0.09586 / 0.1246 PASS | 3.157G | 2.92m |
| **`RC1+Calib-orig`** (`v19+d10x3+d10x1c1+v7c1`) | 0.62008 (52.60%) | 0.63542 | 0.62395 | 0.62277 / 0.61899 | 0.75111 (**65.80%**) | 0.74609 | 0.75278 / 0.75273 | **0.66805** / 0.09640 / 0.1197 PASS | 3.158G | 11.77m |
| **`RC1+Calib`** (`v19+d10x3+d10x1pf3+v7pf3`) | 0.61926 (52.60%) | 0.63537 | 0.62110 | 0.62213 / 0.61839 | 0.74984 (65.40%) | 0.74613 | 0.75246 / 0.75146 | 0.66805 / 0.09637 / 0.1197 PASS | 3.158G | 11.81m |
| **`RC2-Core4`** (`v21+d10x1+v7+v23`) | 0.60903 (50.65%) | **0.63764** | 0.62255 | 0.61527 / 0.61041 | 0.74275 (64.00%) | 0.74647 | 0.74954 / 0.74845 | 0.66295 / 0.09525 / 0.1285 PASS | 3.207G | 12.01m |
| **`RC2-NoV23`** (`v21+d10x1+v7+d10x3`) | 0.61078 (51.30%) | 0.63686 | 0.61741 | 0.61035 / 0.60972 | 0.74747 (65.40%) | **0.75398** | 0.75079 / 0.74945 | 0.66273 / 0.09695 / 0.1211 PASS | 3.198G | 11.86m |
| **`RC2-V19`** (`v21+d10x1+v7+v19`) | 0.62444 (53.25%) | 0.63624 | 0.62846 | 0.62850 / 0.62451 | 0.74171 (64.20%) | 0.74365 | 0.74488 / 0.74371 | 0.66292 / 0.09708 / **0.1148** PASS | 3.198G | 11.91m |
| **`RC2-V23-V19`** (`v21+v23+v7+v19`) | 0.61861 (51.95%) | 0.63521 | 0.62917 | 0.62394 / 0.62209 | 0.74184 (63.80%) | 0.74093 | 0.74659 / 0.74450 | 0.65940 / 0.09581 / 0.1273 PASS | 3.207G | 12.08m |
| **`RC2-5m`** (`v21+d10x1+v7+v23+d10x3`) | 0.62027 (52.60%) | 0.62957 | 0.62734 | 0.62503 / 0.62015 | 0.74848 (65.40%) | 0.74641 | 0.75379 / 0.75366 | 0.66542 / 0.09547 / 0.1192 PASS | 3.207G | 14.96m |
| `RC2-5m-V19` (`v21+d10x1+v7+v23+v19`) | **0.63025** (**54.55%**) | 0.63726 | 0.62485 | **0.63735** / 0.63193 | 0.74563 (64.60%) | 0.74386 | 0.75205 / 0.74982 | 0.66592 / 0.09589 / 0.1211 PASS | 3.207G | 15.01m |
| **`Alt4-V23-D10x1-V7-D10x3`** (`d10x1+v7+v23+d10x3`) | 0.62532 (53.90%) | 0.62825 | 0.62733 | 0.62727 / 0.62670 | **0.75123** (65.60%) | 0.74442 | **0.75543** / **0.75494** | 0.66257 / 0.09500 / 0.1540 PASS | 3.207G | 11.91m |
| `Alt4-V23-D10x1-V7-V19` (`d10x1+v7+v23+v19`) | 0.62839 (**54.55%**) | 0.62954 | 0.62588 | 0.63371 / 0.62988 | 0.74803 (65.00%) | 0.74189 | 0.75457 / 0.75321 | 0.66465 / 0.09523 / 0.1263 PASS | 3.207G | 11.96m |
| `Alt4-V23-V7-V19-D10x3` (`v7+v23+v19+d10x3`) | 0.63003 (**54.55%**) | 0.62749 | 0.62393 | 0.63216 / **0.63454** | 0.74752 (64.80%) | 0.74173 | 0.75596 / 0.75271 | 0.66049 / 0.09555 / 0.1348 PASS | 3.207G | 11.98m |
| **`Alt5-NoV21`** (`d10x1+v7+v23+v19+d10x3`) | 0.62578 (53.90%) | 0.63660 | 0.62689 | 0.63114 / 0.62727 | 0.74947 (65.20%) | 0.74335 | 0.75377 / 0.75319 | 0.66116 / **0.09489** / 0.1274 PASS | 3.207G | 14.91m |

**Paired 5,000-Draw Family-Cluster Bootstrap vs `RC1+Calib-orig` (`0.62008 H1 / 0.75111 NP500`; old `RC1+Calib` ref `0.62570 / 0.75240`):**
- `RC1+Calib` (`pf3`): H1 `-0.00082 [-0.00223, +0.00009]` NS; NP500 `-0.00127 [-0.00454, +0.00121]` NS
- `RC2-Core4`: H1 `-0.01104 [-0.02835, +0.00489]` NS; NP500 `-0.00837 [-0.01777, +0.00092]` NS
- `RC2-NoV23`: H1 `-0.00929 [-0.02728, +0.00601]` NS; NP500 `-0.00364 [-0.00956, +0.00226]` NS
- `RC2-V19`: H1 `+0.00436 [-0.00722, +0.01611]` NS; NP500 **`-0.00940* [-0.01789, -0.00149]` SIG LOSS**
- `RC2-V23-V19`: H1 `-0.00146 [-0.01682, +0.01304]` NS; NP500 `-0.00928 [-0.01905, +0.00038]` NS
- `RC2-5m`: H1 `+0.00019 [-0.01613, +0.01745]` NS; NP500 `-0.00264 [-0.01045, +0.00513]` NS
- `RC2-5m-V19`: H1 `+0.01017 [-0.00379, +0.02575]` NS; NP500 `-0.00548 [-0.01380, +0.00275]` NS
- **`Alt4-V23-D10x1-V7-D10x3`**: H1 **`+0.00524 [-0.00831, +0.02046]`** NS (`+10/-10`); NP500 **`+0.00012 [-0.00929, +0.00963]`** NS (`+37/-28`)
- `Alt4-V23-D10x1-V7-V19`: H1 `+0.00831 [-0.00547, +0.02340]` NS; NP500 `-0.00308 [-0.01179, +0.00584]` NS
- `Alt4-V23-V7-V19-D10x3`: H1 `+0.00996 [-0.00400, +0.02510]` NS; NP500 `-0.00359 [-0.01206, +0.00468]` NS
- **`Alt5-NoV21`**: H1 **`+0.00570 [-0.00181, +0.01641]`** NS (`+8/-7`); NP500 `-0.00164 [-0.00964, +0.00602]` NS (`+30/-22`)

### 3. Exact `rag - norag` Spike Diagnostics & Root-Cause Forensics

| Checkpoint | H1 `>10` (T/FP) | H1 `>5` (T/FP) | H1 `min / mean / max` | NP500 `>10` (T/FP) | NP500 `>5` (T/FP) | NP500 `min / mean / max` |
|---|---:|---:|---|---:|---:|---|
| `v21_zeroce_peakduel_pf3_g8` | 2 (1/1) | 18 (1/17) | -7.06 / -1.73 / +13.02 | 7 (0/7) | 24 (0/24) | -7.81 / -1.83 / +17.79 |
| `data10x_v1_pf3_g8` | 5 (1/4) | 16 (1/15) | -12.80 / -3.44 / +13.95 | 6 (0/6) | 19 (0/19) | -10.26 / -2.60 / +16.69 |
| `v7_arch_pf3_g8` | 7 (1/6) | 31 (1/30) | -6.50 / -0.37 / +18.31 | 8 (0/8) | 45 (0/45) | -5.34 / -0.36 / +20.27 |
| `v23_scale384_zeroce_pf3` | **16** (1/15) | **795** (10/785) | -4.97 / +1.51 / +23.63 | **31** (0/31) | **3925** (61/3864) | -2.73 / +2.78 / +26.97 |
| `v19_peakduel_s3_c1rag` | 5 (1/4) | 19 (1/18) | -2.64 / +0.98 / +12.72 | 14 (0/14) | 31 (0/31) | -3.16 / +1.03 / +19.42 |
| `data10x_v3_c1rag` | 0 (0/0) | 21 (3/18) | -8.73 / -0.10 / +8.48 | 6 (0/6) | 129 (1/128) | -8.44 / +0.25 / +17.32 |
| `data10x_v1_c1rag` | 0 (0/0) | 5 (1/4) | -11.58 / -3.03 / +8.50 | 3 (0/3) | 12 (0/12) | -10.19 / -2.59 / +15.26 |
| `v7_arch_c1_unified_v3` | 0 (0/0) | 5 (1/4) | -7.96 / -1.69 / +9.06 | 4 (0/4) | 11 (0/11) | -7.96 / -1.69 / +13.47 |

**Key Diagnostic Mechanisms Isolated:**
1. **Why `v21_pf3_g8` still lost `-0.03122` H1 (`0.63775 NoRAG -> 0.60653 RAG`) despite cutting `>10` spikes 8x (`16->2`) and `cap4` recovering only `+0.00089`:** Under `SpecEmbed-ANN v2` cross-mass Union RAG donors (`58%` SpecEmbed-v2-only on H1), `v21`'s `lib_readout` emits noisy negative shifts (`mean=-1.73, q_d_sd=0.65–1.14`) that inflate within-query `std(specuni_rag)` by `1.14x–1.39x`. On `qid=59, 46, 123`, pure `SpecUni-RAG` STILL ranks truth #1 (`rk 1->1`), but inflated `std` shrinks truth's `z_su` Rank-1 margin (`3.57->0.53` on `qid=123`, `1.10->0.43` on `qid=46`), allowing `w_c2 * z_q` to overturn truth!
2. **Why `v23_scale384_zeroce_pf3` lifted ensembles despite `16/31` `>10` spikes:** Unlike `v21`/`d10x_v1` (negative RAG shift `-1.7..-3.4`), `v23` has positive RAG lift on BOTH H1 (`+0.00146`) and NP500 (`+0.00857`), is `#2` solo on H1 (`0.61075`, `0.62112` under `cap4`), and adds orthogonal `d_cross=384` + all-time Head-1 `ll_fwd` + Zero-CE invariance. Its residual `>10` FP spikes (`max=+26.97`) are cleanly clipped by C1-safe `cap5` (lifting `Alt4-V23-D10x1-V7-D10x3` to `0.62670 H1 / 0.75494 NP500`).
3. **`ana_tan` (`w_ana_tan=0.15`) & `SpecEmbed-ANN v2` interaction:** On `RC1+Calib-orig`, `ana_tan` cost `-0.00388` H1 (`0.62395 -> 0.62008`, hurting 8/9 ensembles on H1 by `-0.0018..-0.0135` and flat on NP500), explaining most of the gap vs old `RC1+Calib` (`0.62570 H1 / 0.75240 NP500`).

### 4. Selection Recommendation for Sealed `H2` Gate
- **Clear Best 4-Model Ensemble at `main` Defaults (`v10-RC2-Final`):** **`Alt4-V23-D10x1-V7-D10x3`** (`data10x_v1_pf3_g8 + v7_arch_pf3_g8 + v23_scale384_zeroce_pf3 + data10x_v3_c1rag`) — the **ONLY** 4-model combination that beats both `RC1+Calib-orig` and `RC1+Calib(pf3)` on BOTH H1 (`0.62532`, `+0.00524` NS; `cap5 0.62670`) and NP500 (`0.75123`, `#1` of all 22 combos, `+0.00012` NS; `cap5 0.75494`), passes SwapGuard (`0.66257/0.09500/rho 0.1540`), peaks at `3.207 GiB` FP16 VRAM, and projects **`11.91 min`** on 2xT4 400q.
- **Best 5-Model Hedge (`14.91 min` 2xT4, still comfortably inside budget):** **`Alt5-NoV21`** (`data10x_v1_pf3_g8 + v7_arch_pf3_g8 + v23_scale384_zeroce_pf3 + v19_peakduel_s3_c1rag + data10x_v3_c1rag`: H1 **`0.62578`**, NP500 `0.74947`, SwapGuard `0.66116/0.09489/rho 0.1274 PASS`, `cap5 0.62727/0.75319`) — retains `v19_c1rag`'s strong W1 `disj` + `EnvNP` + lower SwapGuard `rho` (`0.1274` vs `0.1540`) to hedge `v23`'s S3 `r_cross` overfit.
- **Epistemic caveat before spending the ONE-SHOT Sealed `H2` Gate:** All gains over `RC1+Calib-orig` are statistically NS on 5k paired bootstrap, `Alt4`/`Alt5` are post-hoc discoveries from the 6-finalist sweep (excluding `v21_pf3_g8` due to its RAG variance inflation), and enabling C1-safe `rag_delta_cap=5.0` (validated on W1 `C1_175` in `rc2-ragguard`) adds `+0.0014` H1 / `+0.0037` NP500 cleanly on `Alt4`/`Alt5` (`0.62670 / 0.75494`).

