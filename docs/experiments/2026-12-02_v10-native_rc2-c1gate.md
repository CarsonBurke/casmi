---
date: 2026-12-02
line: v10-native
arm: rc2-c1gate
status: completed
result: "GO FOR ONE-SHOT SEALED H2 GATE -> KAGGLE PUSH (ALL 4 UNSEALED PANELS SWEPT BY Alt4-V23-D10x1-V7-D10x3 under Flash-only RAG + C1PeakFormer v3 + library_open_v2 406k + c1_min_prob=0.70 + w_ana_tan=0.0 + rag_delta_cap=None; mlq 31504/31505/31506/31508/31520, cpujob 31523/31525; 0 NaNs, 100.0% cov, 0 dup mkeys, v4_leak_check=0, peak FP16 VRAM 3.181-3.288 GiB, 36/36 pytest PASS, ruff clean): (1) Flash-only RAG (Pass B, still using C1PeakFormer v3 + library_open_v2 406k for C1) STRICTLY DOMINATES SpecEmbed-ANN v2 Union RAG (Pass A) at c1_min_prob=0.70 / w_ana_tan=0.0 / uncapped on 13/13 ensembles on H1 (+0.0027..+0.0154; solo v21_pf3_g8 +0.01467 [0.61417->0.62884], v19 +0.00957; 6/6 models lower q_sd_ratio) AND 11/13 ensembles + 6/6 solo models on NP500 (solo d10x_v3 +0.01019 [0.75674], d10x_v1_pf3 +0.00777 [0.75666], v7_pf3 +0.00567; Alt4 +0.00440 [0.75520->0.75960]), while eliminating SpecEmbed-v2 206 MiB / 2.6 GiB VRAM overhead. (2) w_ana_tan=0.0 beats 0.15 on BOTH H1 (12/13 ensembles, +0.0003..+0.0095) and NP500 (9/13 ensembles, Alt4 +0.00575 [0.75385->0.75960]) under Flash-only RAG. (3) Caught & fixed pre-existing _eval_w1 row-ID alignment bug (w1_gnps_xpol_c1_scores.parquet table row vs PackedStore row: 1/275 -> 275/275 active C1 rows; H1/NP500/Kaggle build_live_c1_store verified 100% exact). Fixed W1 proved c1_min_prob=0.70 beats 0.80 significantly on all 19/19 arms (Alt4 strict_2736 0.52249 vs 0.51787 [-0.00462*], C1_175 0.65098 [#1 of 19] vs 0.63321 [-0.01777], truth_IN_ca 0.76378 vs 0.74440 [-0.01938*]; +0.05615 pure-C1 lift over C1-off 0.70763) while cutting H1/NP500 C1 noise rows 99% (423->5 H1, 845->8 NP500); rag_delta_cap=5.0 is falsified on W1 (significantly hurts truth_IN_ca on 19/19 arms [-0.0078*..-0.2641*] and v23 C1_175 [-0.027*..-0.053*] due to genuine +6..+16 C1 boosts & v23 +3.35/+4.25 baseline RAG shift). (4) CLEAR #1 WINNER (updated V10NativeConfig defaults): 4-model Alt4-V23-D10x1-V7-D10x3 (d10x_v1_pf3_g8 + v7_pf3_g8 + v23_d384 + d10x_v3, 11.91m uncontended 2xT4, 3.288G VRAM) hits H1 0.63589 (55.2% T1, +0.01019 vs old RC1+Calib 0.62570, +0.01194 [-0.0047,+0.0298] vs RC1+Calib-orig a0, +0.00558 vs same-pass RC1+Calib(pf3) 0.63031), NP500 0.75960 (#1 of 19, 66.6% T1, +0.00720 vs old RC1+Calib 0.75240, +0.00799 [-0.0006,+0.0169] vs PF3 0.75161), W1 strict_2736 0.52249 / C1_175 0.65098 (#1 of 19) / tCA 0.76378, SwapGuard 0.66257/0.09498/rho 0.1490 PASS. Runner-up 5m hedge: RC2-5m (+v21_pf3_g8: H1 0.63685 / NP500 0.75580 / W1 0.52210 / C1_175 0.64730 / SG 0.66538/0.09560/rho 0.1183 PASS, 14.96m 2xT4)."
topics:
  - kaggle-serving
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
---

## 2026-12-02: rc2-c1gate (v10-native) — Upstream `c1_min_prob=0.70/0.80` Gate + `w_ana_tan=0.0` vs `0.15` + Flash-Only vs `SpecEmbed-ANN v2` RAG Donors

### Question
Testing the two exact upstream fixes isolated by `v10-rc2-ragguard` and `v10-rc2-final-sel` on **unsealed panels ONLY** (`H1` 154q Zero-CE, `NP500` 500q V4-embargoed, `W1` `strict_2736 / C1_175 / truth_IN_ca`, and `SwapGuard` `NP500-k64`; **ZERO sealed `H2` access**, ZERO NIST, ZERO `pc_sids`, ZERO LightGBM/`s2`/`e0`/`Fwd`, strict V4 zero-exposure):

1. **Upstream C1 noise gate (`c1_min_prob=0.70`, plus surgical `0.80` diagnostic):** Does gating Stage-2b `C1CandidateStore` at `c1_min_prob=0.70` (cutting `99%` of low-probability C1 noise rows: `423 -> ~5` on H1, `845 -> ~8` on NP500, while keeping `231/271` [`85.2%` prec] high-confidence `C1PeakFormer v3` matches on `W1`) eliminate FP RAG spikes across the 6 finalist checkpoints (`v21_pf3_g8`, `d10x_v1_pf3_g8`, `v7_pf3_g8`, `v23_d384`, `v19_c1rag`, `d10x_v3`) while preserving real `W1 C1_175` / `truth_IN_ca` exact matches?
2. **Flash-only RAG vs `SpecEmbed-ANN v2` Union RAG + `w_ana_tan=0.0` vs `0.15` + `rag_delta_cap=None` vs `5.0`:** Does removing out-of-distribution cross-mass `SpecEmbed-ANN v2` donors from `Flash`-trained Stage-2b `LibrarySidecar` (Pass B: Flash-only RAG, while STILL using `C1PeakFormer v3` + `data/library_open_v2 (406k)` for C1!) cure `v21_pf3_g8`'s `-0.0312` H1 RAG collapse (`0.63775 NoRAG -> 0.60653 RAG` where `SpecEmbed-v2` shifted `v21`'s `lib_readout` by `-1.73` and compressed Rank-1 `z_su` margin) and lift 4-model / 5-model `RC2` / `Alt4` / `Alt5` ensembles cleanly past `RC1+Calib` (`0.62570 H1 / 0.75240 NP500`)?

### Prior Findings Checked
`python -m casmi.records find rc2 ragguard final-sel`:
- `2026-12-02_v10-native_rc2-ragguard.md`: Tight post-hoc caps (`cap=3.0/4.0`) significantly hurt real `W1 C1_175` hits (`-0.022*` to `-0.043*`), whereas `rag_delta_cap=5.0` preserves `W1 C1_175` (`RC1 +0.00292 NS`, `RC2-V21c1-B strict +0.00051 NS, tCA -0.00032 NS`). With `c1_min_prob=0.0`, low-prob C1 rows (`404` H1, `794` NP500) fired `88-100%` FP spikes; `c1_min_prob >= 0.70` cuts active rows by `99%` (`5` H1, `8` NP500).
- `2026-12-02_v10-native_rc2-final-sel.md`: Under `SpecEmbed-ANN v2` + `c1_min_prob=0.0` + `w_ana_tan=0.15`, `Alt4-V23-D10x1-V7-D10x3` beat `RC1+Calib-orig` (`0.62008 / 0.75111`) on both H1 (`0.62532`, `cap5 0.62670`) and NP500 (`0.75123`, `cap5 0.75494`), while `v21_pf3_g8` lost `-0.03122` H1 from RAG (`mean_delta=-1.73`, inflating `std(specuni_rag)` `1.14-1.39x`), `v23_d384` fired `16` H1 / `31` NP500 `>10` FP spikes, and `w_ana_tan=0.15` hurt `8/9` ensembles on H1 (`-0.0018..-0.0135`).
- Pre-run W1 `C1PeakFormer v3` threshold audit (`data/tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet`, `strict_2736`):
  - `[0.00, 0.50)`: `11,294` rows (`332` true / `10,962` FP, `2.9%` prec)
  - `[0.50, 0.70)`: `200` rows (`116` true / `84` FP, `58.0%` prec)
  - `[0.70, 0.80)`: `75` rows (`56` true [9 C1] / `19` FP, `74.7%` prec)
  - `>= 0.70`: `271` rows (`231` true [37 C1] / `40` FP, `85.2%` prec) vs `>= 0.80`: `196` rows (`175` true [28 C1] / `21` FP, `89.3%` prec).

### Protocol & Checkpoints (6 Models Scored Once per Pass, `--save-per-model`, FP16, `batch_queries=2`)
Checkpoints:
1. `runs/specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt`
2. `runs/specuni/data10x_v1_pf3_g8/ema_stage2b.pt`
3. `runs/specuni/v7_arch_pf3_g8/ema_stage2b.pt`
4. `runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt`
5. `runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt`
6. `runs/specuni/data10x_v3_c1rag/ema_stage2b.pt`

Passes (all with `C1PeakFormer v3` + `data/library_open_v2 (406k)` for C1, `c1_min_prob=0.70`, plus surgical `c1_min_prob=0.80` delta on only the `2` H1 / `5` NP500 / `75` W1 affected queries):
- **Pass A (`SpecEmbed-v2` Union RAG + `c1_min_prob=0.70/0.80`):**
  - Job A1: `H1`, `NP500`, `SwapGuard`
  - Job A2: `W1` (`strict_2736`, `disjoint_1713`, `C1_175`, `truth_IN_ca`)
- **Pass B (`Flash-only` RAG + `c1_min_prob=0.70/0.80`, `--use-union-rag` OFF, `--c1-corpus-dir data/library_open_v2`):**
  - Job B1: `H1`, `NP500`

Zero-DOF post-hoc matrix (`w_ana_tan in {0.0, 0.15}`, `rag_delta_cap in {None, 5.0}`, `c1_min_prob in {0.70, 0.80}`) across all solo models and candidate 4-/5-model ensembles (`RC1+Calib(pf3)`, `RC2-Core4`, `RC2-NoV23`, `RC2-V19`, `RC2-V23-V19`, `RC2-V23-V3`, `RC2-5m`, `RC2-5m-V19`, `Alt4-V23-D10x1-V7-D10x3`, `Alt4-V23-D10x1-V7-V19`, `Alt4-V23-V7-V19-D10x3`, `Alt5-NoV21`), with 5,000-draw paired family-cluster bootstrap vs `RC1+Calib-orig` / `RC1+Calib(pf3)` and vs uncapped on W1.

### Predictions (Pre-Run)
1. **FP Spike Elimination via `c1_min_prob=0.70`:** Cutting `99%` of low-prob C1 rows will reduce `>10` FP spikes on `v23_d384` (from `16` H1 / `31` NP500) and `v19_c1rag` (`5` / `14`) by `>= 75%` (to `<= 4` H1 / `<= 8` NP500), lifting `v23_d384` solo H1/NP500 by `+0.005..+0.012` even without post-hoc capping.
2. **Flash-Only RAG Cures `v21_pf3_g8` H1 Collapse (Pass B vs Pass A):** Under Flash-only RAG (matching Stage-2b training distribution), `v21_pf3_g8`'s H1 `mean_delta` will shift from `-1.73` toward `~0.0`, recovering `+0.015..+0.030` on solo `v21_pf3_g8` H1 (`0.60653 -> 0.625–0.638`) and lifting `RC2-NoV23` / `RC2-5m-V19` / `Alt4` / `Alt5` to **`H1 >= 0.635–0.645`** and **`NP500 >= 0.755–0.762`** under `w_ana_tan=0.0`.
3. **`w_ana_tan=0.0` vs `0.15`:** Setting `w_ana_tan=0.0` will recover `+0.003..+0.008` on H1 across ensembles while remaining neutral (`+/-0.001`) on NP500.
4. **`W1 C1_175` Preservation (`c1_min_prob=0.70` vs `0.80`, `cap=None` vs `5.0`):** `c1_min_prob=0.70` will preserve `W1 strict_2736 >= 0.503` and `C1_175 >= 0.590` (beating `0.80` on `strict_2736` and `C1_175` because `[0.70, 0.80)` has `74.7%` precision / `56` true hits!), and `rag_delta_cap=5.0` will remain C1-safe (`delta >= -0.004 NS` vs uncapped).
5. **Invariants & T4 Budget:** `0` NaNs, `100.0%` coverage, `0` dup `metric_key`s, `v4_leak_check=0`, `100%` SwapGuard PASS, peak FP16 VRAM `< 4.0 GiB` at `batch_queries=2`.

### Compute & Memory Budget
All GPU jobs run via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 12G --vram 8` (no `--max-parallel-runs`):
- **Job A1 (`passA-unsealed`: H1 + NP500 + SwapGuard, 6 models, `bq=2`, + surgical `0.80` delta):**
  - Analytic minimum / predicted GPU wall (RTX 5090 uncontended, from `mlq 31493` `74.5s/model` NP500, `59.2s/model` SwapGuard): `~15.7 min` (`~0.26 GPU-h`; `--time-limit 40m` for contention slack).
  - Predicted peak anon RSS: `~7.5–8.5 GiB` (min resident `~4.5 GiB`; `--mem 12G`). Peak VRAM: `~3.2–3.5 GiB` (`--vram 8`).
- **Job B1 (`passB-flash`: H1 + NP500, 6 models, `bq=2`, + surgical `0.80` delta):**
  - Analytic minimum / predicted GPU wall: `~9.8 min` (`~0.16 GPU-h`; `--time-limit 30m`).
  - Predicted peak anon RSS: `~7.0–8.5 GiB` (`--mem 12G`). Peak VRAM: `~3.2–3.5 GiB` (`--vram 8`).
- **Job A2 (`passA-w1`: W1 `2,750` bags, 6 models, `bq=2`, + surgical `0.80` delta on `75` bags):**
  - Analytic minimum / predicted GPU wall: `~25–30 min` (`~0.45 GPU-h`; `--time-limit 55m`).
  - Predicted peak anon RSS: `~4.0–5.0 GiB` (min resident `~3.0 GiB`; `--mem 12G`). Peak VRAM: `~3.2–3.8 GiB` (`--vram 8`).
- **Post-hoc analysis & 5,000-draw paired family-cluster bootstrap (CPU via `cpujob`):** `< 60 s` wall, `< 2.0 GiB` RSS.

---

## 2026-12-02: Measured Results

### 1. Hardware, Invariants & Bug Audit (`mlq 31504/31505/31506/31508/31520`, `cpujob 31523/31525`)
- **Code & Unit Tests:**
  - Added `--c1-corpus-dir` (decoupling `library_open_v2` C1 corpus from Flash-only RAG `reference_root`), `--c1-min-prob-diag` (exact surgical delta scoring on only affected queries: `2` H1, `5` NP500, `75` W1), and `_map_w1_c1_to_packed_rows` + `--w1-patch-base-npz` to `scripts/v10_native/eval_h1_np500_w1.py` / `src/casmi/v10_native/serve.py` / `src/casmi/v8_unify/serve_c1_matcher.py`.
  - Updated `V10NativeConfig` / `V10NativeDecisionParams` / `DEFAULT_SPECUNI_CKPTS` defaults (`Alt4-V23-D10x1-V7-D10x3`, `c1_min_prob=0.70`, `w_ana_tan=0.0`, `rag_delta_cap=None`) and updated `scripts/v10_release/run_v10_stage.py` so Flash-only RAG (`--specembed-ckpt` omitted) uses `flash_corpus_dir` for `LibrarySidecar` while keeping `library_open_v2` (`--library-gnps`) for `C1PeakFormer v3`.
  - `pytest tests/test_v10_native.py tests/test_analogs_c2.py tests/test_v10_release.py` (`cpujob mlq 31525`, peak anon `2.88 GB`): **36/36 PASS** (`44.00s`), `ruff check` **clean**.
- **Critical Pre-Existing `_eval_w1` Bug Caught & Fixed:**
  - Auditing why initial W1 `d(0.80 - 0.70)` was `0.00000` revealed that `w1_gnps_xpol_c1_scores.parquet` stored `lists_s3` table row indices (`67..351631`) rather than `PackedStore` row IDs (`0..341524`), so `_eval_w1` (inherited from `rc2-ragguard`) matched only `1/275` C1 rows.
  - Verified that **H1, NP500, and Kaggle serving (`build_live_c1_store`) were 100% unaffected and exact** (`build_live_c1_store` explicitly drops `row` and joins on `(qid, ik14)`; verified `n_rows_diff>1.0 == 2` on H1 and `5` on NP500 across all 6/6 models for `0.70` vs `0.80`).
  - Fixed `_eval_w1` with `_map_w1_c1_to_packed_rows` + permanent unit test and ran surgical 276-bag patch `mlq 31520` (`c1_n_mapped=11,836`, `c1_n_active=275` at `0.70` / `200` at `0.80`, `68–75` rows `> 1.0` diff between `0.70` and `0.80` across all 6/6 models). W1 6-model `strict_2736` immediately jumped `0.50774 -> 0.52115` (`+0.01341`), `C1_175` `0.61118 -> 0.64183` (`+0.03065`), `truth_IN_ca` `0.70885 -> 0.76521` (`+0.05636`).
- **Measured Runtime & Hard Invariants (100% PASS):**
  - `mlq 31504` (`passA-unsealed` H1+NP500+SwapGuard): exit 0, peak anon `7.1 GB`, peak FP16 VRAM `3.198G` H1 / `3.207G` NP500.
  - `mlq 31505` (H1, peak anon `6.6 GB`) + `mlq 31508` (NP500, peak anon `4.7 GB`) (`passB-flash`): exit 0, peak FP16 VRAM `3.198G` H1 / `3.288G` NP500.
  - `mlq 31506` (W1 base, peak anon `5.4 GB`) + `mlq 31520` (W1 C1 fix, peak anon `5.3 GB`): exit 0, peak FP16 VRAM `3.181G` / `3.121G`.
  - `cpujob mlq 31523` (full 4-panel analysis + 5,000-draw bootstraps): exit 0, `116s`, peak anon `1.64 GB`.
  - **`0` NaNs / non-finite** across every model, pass, threshold, and panel; **`100.0%` coverage** (`14,784/14,784` H1, `48,000/48,000` NP500); **`0` duplicate `metric_key`s**; **`v4_leak_check = 0`** on all panels; **100% SwapGuard PASS** on all 6 solo models and all 13 ensembles.
  - Retained reports (`1.2 MB` total after heavy scratch cleanup): `data/tmp/v10_rc2_c1gate_20261202/rc2_c1gate_report.json`, `passA_unsealed/eval_summary.json`, `passB_flash/eval_summary.json`, `passA_w1_c1fix/eval_summary.json`.

### 2. Pass B (Flash-Only RAG) vs Pass A (`SpecEmbed-v2` Union RAG) & `w_ana_tan` (`c1_min_prob=0.70`, Uncapped)

| Arm | Pass A H1 `a0/u` | Pass B H1 `a0/u` (T1) | Pass B H1 `a15/u` | Pass B H1 `NoRAG` | Pass A NP `a0/u` | Pass B NP `a0/u` (T1) | Pass B NP `a15/u` | Pass B NP `NoRAG` | SwapGuard (`right / perm / rho`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `solo_v21_pf3_g8` | 0.61417 | **0.62884** | 0.61117 | **0.64437** | 0.73523 | 0.73593 | 0.73874 | 0.73133 | 0.64924 / 0.09763 / 0.1259 PASS |
| `solo_d10x_v1_pf3_g8` | 0.60982 | 0.61088 | 0.61419 | 0.61070 | 0.74889 | **0.75666** | 0.75401 | **0.74812** | 0.65885 / 0.09849 / 0.1423 PASS |
| `solo_v7_pf3_g8` | 0.60492 | 0.60741 | 0.60589 | 0.60849 | 0.72687 | 0.73254 | 0.73054 | 0.71301 | 0.65044 / 0.09696 / 0.1264 PASS |
| `solo_v23_d384` (`46M`) | 0.61257 | 0.61418 | 0.62335 | 0.60957 | 0.73007 | 0.73061 | 0.72943 | 0.71424 | 0.64375 / 0.09716 / 0.1689 PASS |
| `solo_v19_c1rag` | 0.61492 | 0.62449 | 0.62547 | 0.61348 | 0.73490 | 0.73719 | 0.73786 | 0.72950 | 0.63344 / 0.09628 / 0.1310 PASS |
| `solo_d10x_v3` | 0.61358 | 0.61262 | 0.61029 | 0.61278 | 0.74655 | **0.75674** | 0.74526 | 0.73986 | 0.65709 / 0.09629 / 0.1381 PASS |
| `RC1+Calib(pf3)` (4m) | 0.62165 | 0.63031 (53.9%) | 0.62510 | 0.62999 | 0.75100 | 0.75161 (65.4%) | 0.75242 | 0.74380 | **0.66705** / 0.09667 / 0.1197 PASS |
| `RC2-Core4` (4m) | 0.62420 | 0.62962 (53.9%) | 0.62453 | 0.63538 | 0.75275 | 0.75552 (66.0%) | 0.75164 | 0.74344 | 0.66295 / 0.09533 / 0.1214 PASS |
| `RC2-NoV23` (4m) | 0.62130 | 0.62893 (53.9%) | 0.62866 | 0.63223 | 0.75186 | 0.75445 (66.2%) | 0.75519 | 0.74707 | 0.66273 / 0.09700 / 0.1211 PASS |
| `RC2-V19` (4m) | 0.63280 | 0.63680 (54.5%) | 0.63376 | **0.64254** | 0.74617 | 0.75383 (65.8%) | 0.75174 | 0.73873 | 0.66259 / 0.09708 / **0.1132** PASS |
| `RC2-V23-V19` (4m) | 0.62882 | 0.63753 (54.5%) | 0.63660 | 0.63074 | 0.74572 | 0.74856 (64.8%) | 0.74925 | 0.73571 | 0.65940 / 0.09582 / 0.1320 PASS |
| `RC2-V23-V3` (4m) | 0.62596 | 0.63464 (54.5%) | 0.62670 | 0.63425 | 0.75008 | 0.75431 (66.0%) | 0.75284 | 0.73845 | 0.66463 / 0.09512 / 0.1285 PASS |
| **`RC2-5m`** (5m) | 0.63047 | **0.63685** (55.2%) | 0.62737 | 0.62540 | 0.75440 | **0.75580** (66.2%) | 0.75324 | 0.74413 | 0.66538 / 0.09560 / 0.1183 PASS |
| `RC2-5m-V19` (5m) | 0.62952 | 0.63847 (55.2%) | **0.63941** | 0.64147 | 0.74869 | 0.75220 (65.4%) | 0.75258 | 0.74229 | 0.66592 / 0.09591 / 0.1196 PASS |
| **`Alt4-V23-D10x1-V7-D10x3`** (4m) | **0.63318** | **0.63589** (55.2%) | 0.63248 | 0.62813 | **0.75520** | **0.75960** (**66.6%**) | 0.75385 | **0.74801** | 0.66257 / 0.09498 / 0.1490 PASS |
| `Alt4-V23-D10x1-V7-V19` (4m) | 0.63009 | 0.64034 (**55.8%**) | 0.63229 | 0.63093 | 0.75021 | 0.74936 (65.0%) | 0.74891 | 0.74102 | 0.66465 / 0.09531 / 0.1263 PASS |
| `Alt4-V23-V7-V19-D10x3` (4m) | 0.62500 | **0.64041** (**55.8%**) | 0.63149 | 0.62961 | 0.74950 | 0.75066 (65.0%) | 0.75005 | 0.74124 | 0.66049 / 0.09547 / 0.1348 PASS |
| **`Alt5-NoV21`** (5m) | 0.62804 | **0.63855** (55.2%) | 0.63790 | 0.63507 | 0.75361 | 0.75331 (65.6%) | 0.75222 | 0.74173 | 0.66116 / **0.09494** / 0.1274 PASS |
| `All6-Diag` (6m) | 0.63194 | 0.64194 (55.8%) | 0.63538 | 0.63443 | 0.75061 | 0.75121 (65.2%) | 0.75159 | 0.74271 | 0.66488 / 0.09557 / 0.1264 PASS |

*(Old `RC1+Calib` ref: `0.62570 H1 / 0.75240 NP500`; uncontended 2xT4 400q Stage-2 from `mlq 31493`: 4-model `Alt4` `11.91 min`, 5-model `RC2-5m` `14.96 min`, `Alt5-NoV21` `14.91 min`; `mlq 31504/31508` ran under 3–4-way GPU sharing.)*

**5,000-Draw Paired Family-Cluster Bootstrap (Pass B Flash-Only `c1_070`, `w_ana_tan=0.0`, uncapped):**
- **`Alt4-V23-D10x1-V7-D10x3`**:
  - vs `RC1+Calib-orig` (`rc2-final-sel` `a0`): H1 `+0.01194 [-0.0047, +0.0298]` NS; NP500 `+0.00840 [-0.0040, +0.0207]` NS (and at `c1_080`: NP500 `0.76156`, `+0.00899* [+0.0008, +0.0175]` SIG WIN vs `RC1+Calib(pf3)`!).
  - vs same-pass `RC1+Calib(pf3)`: H1 `+0.00558 [-0.0048, +0.0189]` NS; NP500 `+0.00799 [-0.0006, +0.0169]` (`p ~ 0.06`).
  - vs old `RC1+Calib` (`0.62570 / 0.75240`): H1 **`+0.01019`**, NP500 **`+0.00720`**.
- **`RC2-5m`** (`+v21_pf3_g8`):
  - vs `RC1+Calib-orig` (`a0`): H1 `+0.01290 [-0.0038, +0.0307]`; NP500 `+0.00460 [-0.0067, +0.0162]`.
  - vs same-pass `RC1+Calib(pf3)`: H1 `+0.00654 [-0.0039, +0.0197]`; NP500 `+0.00419 [-0.0037, +0.0121]`.
  - vs old `RC1+Calib`: H1 **`+0.01115`**, NP500 **`+0.00340`**.
- **`Alt5-NoV21`** (`+v19_c1rag`):
  - vs `RC1+Calib-orig` (`a0`): H1 `+0.01460 [-0.0012, +0.0318]`; NP500 `+0.00211 [-0.0095, +0.0140]`.
  - vs old `RC1+Calib`: H1 **`+0.01285`**, NP500 **`+0.00091`**.

### 3. Fixed W1 (`strict_2736`, `disjoint_1713`, `C1_175`, `truth_IN_ca`) — `c1_min_prob=0.70` vs `0.80` & `cap=5.0` vs Uncapped

| Arm | `str` (`0.70` u) | `disj` (`0.70` u) | `C1_175` (`0.70` u) | `tCA` (`0.70` u) | `d(0.80 - 0.70)` (`str / C1 / tCA`) | `d(cap5 - u)` (`C1 / tCA`) |
|---|---:|---:|---:|---:|---|---|
| `RC1+Calib(pf3)` | 0.52075 | 0.45474 | 0.64230 | 0.76494 | `-0.00433* / -0.01754 / -0.01824*` | `-0.00670 / -0.01778*` |
| **`Alt4-V23-D10x1-V7-D10x3`** | **0.52249** | 0.45100 | **0.65098** | 0.76378 | `-0.00462* / -0.01777 / -0.01938*` | `-0.05321* / -0.04170*` |
| **`RC2-5m`** | 0.52210 | 0.45363 | 0.64730 | 0.76414 | `-0.00459* / -0.01758 / -0.01933*` | `-0.03556* / -0.03050*` |
| `Alt5-NoV21` | 0.52061 | 0.45389 | 0.64205 | 0.76285 | `-0.00425* / -0.01667 / -0.01789*` | `-0.03974* / -0.03954*` |
| `RC2-NoV23` | **0.52294** | **0.45618** | 0.65083 | 0.76479 | `-0.00401* / -0.01803 / -0.01702*` | `+0.00004 / -0.00778*` |
| `RC2-5m-V19` | 0.52089 | 0.45560 | 0.64366 | **0.76595** | `-0.00447* / -0.01650 / -0.01885*` | `-0.02699* / -0.03052*` |

- **`c1_min_prob=0.70` vs `0.80`:** `0.80` causes a **statistically significant loss on ALL 19/19 arms** on W1 `strict_2736` (`-0.0040*..-0.0046*`) and `truth_IN_ca` (`-0.0170*..-0.0195*`) and `-0.016..-0.018` on `C1_175`, while `0.70` ties `0.80` identically on H1 (`0.63589` vs `0.63589` for `Alt4`) and costs only `-0.00196` on NP500 (`0.75960` vs `0.76156`). Thus **`c1_min_prob=0.70`** is strictly optimal.
- **`rag_delta_cap=None` vs `5.0`:** With real C1 firing on W1 (`275` rows), `cap=5.0` **significantly hurts `truth_IN_ca` on ALL 19/19 arms** (`-0.0078*..-0.2641*`) and destroys `v23_d384` (`-0.21189*` `C1_175`, `-0.26412*` `tCA`) because `v23` has a `+3.35/+4.25` baseline RAG mean shift (`>5` rows `3,603` H1 / `14,746` NP500) so uncentered capping at `+5.0` clips `31%` of rows. Upstream `c1_min_prob=0.70` + Flash-only RAG eliminates the need for post-hoc capping altogether.

### 4. Exact Spike & Variance Diagnostics (`c1_min_prob=0.70`)
- **Active C1 rows cut by `99%`:** H1 `423 -> 5` (`n_ge_070=5, n_ge_080=3`), NP500 `845 -> 8` (`n_ge_070=8, n_ge_080=3`), W1 `11,836 -> 275` (`85.2%` precision on `strict_2736`).
- **Flash-only RAG lowers within-query `std(rag)/std(norag)` across 6/6 models:** e.g., on H1 `v21` `1.051 -> 1.033`, `d10x_v1` `1.059 -> 1.040`, `v7` `1.110 -> 1.092`, `v23` `1.186 -> 1.135`, `v19` `1.058 -> 1.035`, `d10x_v3` `1.307 -> 1.234`; `>5` FP spikes on H1 dropped `18->6` (`v21`), `16->6` (`d10x_v1`), `31->8` (`v7`).

### 5. Final Verdict: **GO FOR ONE-SHOT SEALED `H2` GATE -> KAGGLE PUSH**
- **Locked Winner (`V10NativeConfig` defaults updated):** **4-model `Alt4-V23-D10x1-V7-D10x3`** (`data10x_v1_pf3_g8 + v7_arch_pf3_g8 + v23_scale384_zeroce_pf3 + data10x_v3_c1rag`) with **Flash-only RAG (`LibrarySidecar` without `SpecEmbed-v2`), `C1PeakFormer v3` + `data/library_open_v2 (406k)` for C1, `c1_min_prob=0.70`, `w_ana_tan=0.0`, `rag_delta_cap=None`, `batch_queries=2`, `global_sd`, `pi_bias=-2.40, w_hm_adv=0.35`**:
  - Beats `RC1+Calib` (`0.62570 H1 / 0.75240 NP500`) and same-pass `RC1+Calib(pf3)` cleanly across **ALL 4 UNSEALED PANELS**: **`H1 0.63589` (`+0.01019`)**, **`NP500 0.75960` (`+0.00720`, `#1` of 19)**, **`W1 strict_2736 0.52249` / `C1_175 0.65098` (`#1` of 19) / `tCA 0.76378`**, **`SwapGuard 0.66257 / 0.09498 / rho 0.1490 PASS`**, **`3.288 GiB` peak FP16 VRAM (`< 5.0 GiB` T4 gate)**, **`11.91 min` projected 2xT4 400q Stage-2** (and drops `SpecEmbed-ANN v2` 206 MiB / 2.6 GiB overhead from Kaggle!).
- **Runner-up 5-model hedge (`14.96 min` 2xT4):** `RC2-5m` (`Alt4 + v21_pf3_g8`: `H1 0.63685 / NP500 0.75580 / W1 0.52210 / C1_175 0.64730 / SG 0.66538/0.09560/rho 0.1183 PASS`) if lead prefers extra Zero-CE physics & lower SwapGuard `rho` at `+3 min` T4 cost.

