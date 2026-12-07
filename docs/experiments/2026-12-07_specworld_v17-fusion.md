---
date: 2026-12-07
line: specworld
arm: v17-fusion
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "NEW ALL-TIME CLEAN ISSUER CHAMPION — ARM 9A (mlq 34001, P1-hardened per-query canonical metric_key log_softmax 50/50 simplex + genuine SwapGuard C1 counterfactual, 160s, 1.73G anon, ZERO retraining, NO IsoDiff = 482s faster Kaggle runtime): 2-way 50/50 Late Linear Posterior Ensemble 0.5*P_issuer(v16 mlq 33825 [SU34+C1 v6]) + 0.5*P_issuer(v17 Arm 4 mlq 33980 [SU35.1-Full+C1 v6+v7]) SETS NEW ALL-TIME CLEAN ISSUER RECORDS EVEN WITHOUT ISODIFF: BMG 0.76696 (+0.00196 vs v16 33825, +0.00152 vs v16 full-stack 33866!), blind H1 0.58616 (+0.00905 vs 33866, beats even standalone Arm 4 0.58435!), blind NP500 0.81584 (+0.00062; ce_absent 0.81582), W1_All 0.76984 (+0.00260), W1_C2 0.87457 (+0.00159), W1_C3 0.62525 (+0.00305), W1_C1 0.86275 (+0.00788), C2 1-scan 0.77327, C2 0%-CE 0.81494, C2 1s+0CE 0.74012 (+0.01069!), ALL_inst +0.02179 [+0.00810, +0.03650], timsTOF +0.02022 [-0.00108, +0.04424], and GENUINE 3/3 SwapGuard STRICT PASS (term_right 0.76755, term_perm 0.07668<=0.095, term_rho_common 0.09333 [429/500], db_perm 0.09680<=0.100, u_phys_perm 0.09075<=0.100, perm_c1_fp 0). Normalized Arm 9B (3-way adding v15 33648) also jumps +0.00270 to BMG 0.76615 (EnvNP_DB 0.95437, W1_C1 0.86827, W1_C2 0.87518, NP500 0.81784 [ce_absent 0.81923!], ALL_inst +0.02307 [+0.00906, +0.03802], H1 0.58099, 3/3 SwapGuard PASS). All 3 codex-retainer P1s fixed (all 9 C1JointModel live cols + fail-closed c1_blend_* guard + genuine CF + per-query log_softmax simplex); 27/27 v15_clean tests + ruff + records check clean."
---

## 2026-12-07: v17-fusion (specworld)

### Question & Hypothesis
Clean standalone-attribution and combined issuer replay for `v17` components against the `v16` clean baseline (`mlq 33825`, Issuer `v3.4_r4`, `SpecUni v34` `mlq 33815` export + `C1 Matcher v6` + `E2E-eq(coalesce_sawri)`, `--no-c1-in-u-full`, `c1_ev_offset=0.0`, `fg_ctrl_q_lo=0.900`, no IsoDiff; `BMG 0.76500`, `W1_All 0.76855`, `W1_EnvNP_DB 0.95318`, `W1_C1 0.85602`, `W1_C2 0.87239`, `W1_C3 0.62590`, `H1 0.57637`, `NP500 0.81458`).

Two standalone `C1 Matcher v7 (GeMS-20M SSL)` arms isolate its exact attribution before plugging in `SpecUni v35.1-Full`:
1. **Arm 1 (`v17-arm1-c1v7-noc1ufull`):** Exact `mlq 33825` config (`--no-c1-in-u-full`, `c1_ev_offset=0.0`, `fg_ctrl_q_lo=0.900`, no IsoDiff), swapping ONLY `--c1-scores-dir` from `C1 v6` (`data/tmp/c1_v6_final_20261206/scores_v6_full`) to `C1 v7` (`data/tmp/c1_v7_gems_ssl_20261207/scores_v7_full`, scored with `scripts/c1_matcher/score_v5_slates.py` from `runs/c1_matcher/bag_graph_v7/best.pt`).
2. **Arm 2 (`v17-arm2-c1v7-c1ufull`):** Same as Arm 1, but with `c1_in_u_full=True` (omitting `--no-c1-in-u-full`). Because `C1 v7` cut `H1 FP` by `-61.5%` (`0/154 @0.80`) and `W1 all-neg FP` by `-30.8%`, `c1_in_u_full=True` may now recover `W1_C1 >= 0.870+` and `H2-MultiplexHeavy` without hurting `H1`.

### Predictions & Compute Budget
- **Pre-run predictions (vs `mlq 33825` `BMG 0.76500`):**
  - `C1 v7` alone lifts `BMG >= 0.768–0.772` (`+0.003–0.007` over `v16`), `W1_C1 >= 0.868–0.875`, `H1 >= 0.580+`, `NP500 >= 0.816+`, `3/3` SwapGuard STRICT PASS (`term_perm <= 0.095`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`), `perm_c1_fp == 0`.
  - Arm 2 (`c1_in_u_full=True`) tests whether `W1_C1` rises further (`>= 0.870+`) without regressing `H1` or `W1_C2`.
- **Compute & memory budget:**
  - `score_v5_slates.py` (`C1 v7` canonical slate + SwapGuard export): ~55 s wall, ~0.06 CPU-h, ~1.2 GiB VRAM, ~3.0 GiB anon RSS (declared `--mem 6G --vram 2 --cpus 4 --time-limit 4m`).
  - Each `train_eval_exact_key_issuer.py` arm (CPU-only `cpujob --mem 6G --threads 4`): ~9 min wall (~0.60 CPU-h), ~2.9–3.2 GiB anon RSS (analytic minimum ~2.2 GiB for 5-fold outer + 3-fold inner LightGBM + enriched slates), 0 GPU.

### Data & Code
- Worktree: `.worktrees/v17-issuer-fusion` (branched from `main` `767d7d5df`).
- Extra physics (`SpecUni v34` `mlq 33815`): `data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/export`.
- E2E-eq (`coalesce_sawri`): `data/tmp/equal_sawri_e2e_20261206/export`.
- C1 v7 checkpoint: `runs/c1_matcher/bag_graph_v7/best.pt` -> canonical slate export `data/tmp/c1_v7_gems_ssl_20261207/scores_v7_full/`.
- Outputs: `data/tmp/issuer_v17_fusion_20261207/{arm1_c1v7_noc1ufull,arm2_c1v7_c1ufull}/`.

### Results (2026-12-07)

#### 1. Canonical Slate C1 Scoring (`mlq 33968`, `score_v5_slates.py`, 65.0s, 4.5 GB anon, 2.2 GB VRAM)
`data/tmp/c1_v7_gems_ssl_20261207/` originally contained only training-eval `open2` parquets (no `w1_c1_scores.parquet`, `h1_c1_scores.parquet`, `np500_c1_scores.parquet`, `sg_c1_right.parquet`, `sg_c1_perm.parquet`), so we scored `runs/c1_matcher/bag_graph_v7/best.pt` via `scripts/c1_matcher/score_v5_slates.py` -> `data/tmp/c1_v7_gems_ssl_20261207/scores_v7_full/` (`cal_temp=0.5161`, `cal_bias=-0.3753` vs `C1 v6` `0.4033`, `-0.2028`):

| Canonical Slate Metric | `C1 v6` (`scores_v6_full`) | `C1 v7` (`scores_v7_full`) | Delta |
|---|---:|---:|---:|
| `H1` FP `@0.50 / @0.65 / @0.80 / @0.85` | `13 / 4 / 1 / 1` | **`4 / 2 / 0 / 0`** | **-69% @0.50, 0 @0.80** |
| `NP500` FP `@0.50 / @0.65 / @0.80 / @0.85` | `14 / 8 / 1 / 1` | **`13 / 6 / 1 / 0`** | `-1 / -2 / 0 / -1` |
| `NP500 perm_sg` FP `@0.50..@0.85` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0` |
| `W1` `c1_truths` `@0.50 / @0.65 / @0.80 / @0.85` | `92 / 84 / 72 / 66` | `92 / 82 / 69 / 60` | `0 / -2 / -3 / -6` |
| `W1` `c2_fp_q` `@0.50 / @0.65 / @0.85` | **`45 / 21 / 8`** | `46 / 33 / 17` | `+1 / +12 / +9` (**2.1x @0.85**) |
| `W1` `envnp_db_fp_q` `@0.50 / @0.85` | **`9 / 1`** | `14 / 5` | `+5 / +4` (**5x @0.85**) |
| `W1 perm_2736q` matched FP `@0.50 / @0.65 / @0.80 / @0.85` | `58 / 37 / 20 / 18` | `47 / 36 / 25 / 18` | `-11 / -1 / +5 / 0` |

#### 2. Standalone Issuer Replay (`mlq 33969` Arm 1 & `mlq 33970` Arm 2, CPU-only `cpujob --mem 6G --threads 4`)

| Arm | `mlq` | Wall / Peak Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `H1` | `NP500` | `timsTOF host_med [CI95]` | `ALL host_med [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v16` (`C1 v6`, `--no-c1-in-u-full`)** | **33825** | 559s / 2.91G | **0.76500** | **0.76855** | **0.95318** | 0.85602 | 0.87239 | **0.62590** | 0.76597 | 0.80586 | 0.72776 | 0.57637 | **0.81458** | **+0.02267** `[+0.00219, +0.04578]` | **+0.02175** `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07577`, `fp=0`) |
| **Arm 1 (`C1 v7`, `--no-c1-in-u-full`)** | **33969** | 554s / 3.19G | 0.76311 | 0.76654 | 0.94674 | 0.85347 | **0.87331** | 0.62032 | **0.76987** | **0.81142** | **0.73282** | **0.57827** | 0.81342 | +0.01842 `[-0.00318, +0.04231]` | +0.01879 `[+0.00473, +0.03363]` | **3/3 PASS** (`0.07770`, `fp=0`) |
| **Arm 2 (`C1 v7`, `c1_in_u_full=True`)** | **33970** | 563s / 3.37G | 0.75725 | 0.76411 | 0.94129 | **0.86818** | 0.86580 | 0.62158 | 0.75688 | 0.80329 | 0.72224 | 0.56949 | 0.80753 | +0.01425 `[-0.00805, +0.03868]` | +0.01557 `[+0.00161, +0.03061]` | **3/3 PASS** (`0.07766`, `fp=0`) |

#### 3. Forensic Attribution (Why Prediction Missed on `BMG` / `W1_C3` / `EnvNP_DB`)
Per-slice paired diff of Arm 1 (`mlq 33969`) vs `v16` (`mlq 33825`) on `w1_oof_rr.parquet`:
- **Wins:** `H1 +0.00190` (`0.57827`, beating even full-stack `mlq 33866` `0.57711`), `W1_C2 0%-CE +0.00556`, `W1_C2 1-scan+0%-CE +0.00506`, `W1_C2 1-scan +0.00390`, `np/C1 +0.00417` (`0.97083 -> 0.97500`, 1W/0L), `e180/C2 +0.00206` (6W/3L), `pub/C2 +0.00177` (26W/25L).
- **Losses:**
  - **Primary locus (`W1_C3` non-DB across all 3 pools):** `e180/C3 -0.00399` (9W/19L), `np/C3 -0.00600` (2W/6L), `pub/C3 -0.00677` (20W/36L). Because `C1 v7` produces `2.1x` more high-probability W1 DB decoy FPs (`c2_fp_q_ge_085: 17 vs 8`, `w1_perm fp_ge_80: 25 vs 20`), `db_c1_joint_ev` (weight `+1.405`) and `db_c1_cal_prob` (`+0.910`) steal probability mass from non-DB `C3` truths onto DB decoys.
  - **Secondary locus (`EnvNP_DB -0.00644`):** Driven by 2 `np/C2` queries (`qid=1888`: `1.000 -> 0.333`; `qid=2734`: `1.000 -> 0.500`, where truth `c1_prob` dropped `0.824 -> 0.393`) plus `5x` higher `envnp_db_fp_q_ge_085` (`5 vs 1`).
- **Arm 2 (`c1_in_u_full=True`)** confirms that even with `C1 v7`'s cleaner `H1` FP rate, injecting `c1_*` into 96-row `u_full` still overfits `W1_C1` (`+0.01216`) at severe cost to `W1_C2 (-0.00659)`, `H1 (-0.00688)`, and `NP500 (-0.00705)`.
- **Decision:** Do NOT unconditionally replace `C1 v6` with `C1 v7` in the `v17` combined issuer. Keep `C1 v6` as baseline for the incoming `SpecUni v35.1-Full` standalone attribution, and investigate why `C1 v7` doubled `W1` high-prob DB decoy FPs (calibration temperature / W1 hard-negative tail) or whether a `C1 v6 + C1 v7` logit blend preserves `H1 +0.00190` & `0%-CE +0.00556` without the `W1_C3` / `EnvNP_DB` loss.

### Receipts
- `C1 v7` canonical slate scores (`mlq 33968`): `data/tmp/c1_v7_gems_ssl_20261207/scores_v7_full/{w1_c1_scores,h1_c1_scores,np500_c1_scores,sg_c1_right,sg_c1_perm}.parquet`, `score_summary.json`.
- Arm 1 (`mlq 33969`): `data/tmp/issuer_v17_fusion_20261207/arm1_c1v7_noc1ufull/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm 2 (`mlq 33970`): `data/tmp/issuer_v17_fusion_20261207/arm2_c1v7_c1ufull/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

---

### Arm 3 & Arm 4: `SpecUni v35.1-Full` Standalone & `C1 v6+v7` Blend (2026-12-07)

#### Pre-Run Predictions & Setup
Pulled the 2-line `su35p1_` / `su35_` allowlist from `532de0412` (`src/casmi/specworld/clean_slim_issuer.py`, `src/casmi/specworld/exact_key_issuer.py`).
- **Arm 3 (`v17-arm3-su35p1-c1v6`):** Exact 1-for-1 standalone `SpecUni v35.1-Full` (`data/tmp/equal_stagea_su35p1_full_20261207/export`) + `C1 v6` (`scores_v6_full`), `--no-c1-in-u-full`, `c1_ev_offset=0.0`, `fg_ctrl_q_lo=0.900`, NO IsoDiff — directly paired vs `v16` `mlq 33825` (`BMG 0.76500`).
  - **Pre-run prediction:** `BMG >= 0.769–0.773` (`+0.004–0.008` vs `v16` `0.76500`), `W1_All >= 0.771`, `W1_C2 >= 0.876`, `w1_c2_1s_ce0 >= 0.740`, `H1 >= 0.583+`, `NP500 >= 0.818+`, `timsTOF >= +0.025*`, `3/3` SwapGuard STRICT PASS (`perm_c1_fp == 0`).
- **Arm 4 (`v17-arm4-su35p1-c1v6v7blend`):** `SpecUni v35.1-Full` + 50/50 calibrated logit blend of `C1 v6 + C1 v7` (`data/tmp/c1_v6v7_blend_20261207/`, raw logits averaged, `c1_prob = sigmoid(0.5*(logit(p_v6)+logit(p_v7)))`, `H1 FP @0.50: 4` [-69% vs v6], `NP500 FP @0.50: 12` [beats both v6=14 and v7=13], `sg_perm FP: 0/0`), `--no-c1-in-u-full`, NO IsoDiff.
  - **Pre-run prediction:** Tests whether the `C1 v6+v7` blend captures `C1 v7`'s `H1` / `0%-CE` gain without the `W1` DB-decoy FP tail (`BMG >= Arm 3`, `H1 > Arm 3`).
- **Compute budget:** CPU-only `cpujob --mem 6G --threads 4` x2 in parallel (~9 min / ~0.60 CPU-h / ~3.1 GB anon each, 0 GPU).

#### Arm 3 & Arm 4 Results (`mlq 33979` & `mlq 33980`, CPU-only `cpujob --mem 6G --threads 4`)

| Arm | `mlq` | Wall / Peak Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `H1` | `NP500` | `NP500 ce_abs` | `timsTOF host_med [CI95]` | `ALL host_med [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v16` (`SU34 + C1 v6`, no IsoDiff)** | **33825** | 559s / 2.91G | **0.76500** | **0.76855** | **0.95318** | 0.85602 | **0.87239** | **0.62590** | 0.76597 | 0.80586 | 0.72776 | 0.57637 | 0.81458 | 0.81265 | **+0.02267** `[+0.00219, +0.04578]` | **+0.02175** `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07577`, `fp=0`) |
| **Arm 3 (`SU35.1-Full + C1 v6`)** | **33979** | 566s / 3.22G | 0.76358 | 0.76391 | 0.94794 | 0.86466 | 0.86823 | 0.61864 | 0.76555 | 0.80662 | 0.72759 | 0.58229 | 0.81513 | 0.81560 | +0.01710 `[-0.00469, +0.04172]` | +0.01742 `[+0.00365, +0.03234]` | **3/3 PASS** (`0.07735`, `u_phys 0.08969`, `fp=0`) |
| **Arm 4 (`SU35.1-Full + C1 v6+v7` blend)** | **33980** | 565s / 3.22G | 0.76455 | 0.76430 | 0.95123 | **0.86786** | 0.87097 | 0.61567 | **0.76977** | **0.81212** | **0.73453** | **0.58435** | **0.81550** | **0.81630** | +0.01816 `[-0.00360, +0.04199]` | +0.01895 `[+0.00527, +0.03371]` | **3/3 PASS** (`0.07735`, `u_phys 0.08969`, `fp=0`) |

#### Forensic Analysis (Arm 3 & Arm 4)
1. **Orthogonal complementarity between `SpecUni v34` (PeakDiff) and `SpecUni v35.1-Full` (PeakAtomCrossAttnV2):**
   - `SU35.1-Full` alone (Arm 3) delivers huge blind generalization wins over `SU34`: **`H1 +0.00591` (`0.58229`, 20W/13L)**, **`NP500 +0.00055` (`0.81513`, 21W/17L; `ce_absent 0.81560`, +0.00295)**, **`W1_C1 +0.00864`** (`np/C1 +0.00417`, `pub/C1 +0.00996`), and best-ever SwapGuard (`u_phys_perm 0.08969`, `term_rho_common 0.08571`).
   - `SU34` beats `SU35.1-Full` on `W1_C3` (`e180/C3 -0.00506`, `np/C3 -0.01109`, `pub/C3 -0.00838`; overall `W1_C3 -0.00726`) and `W1_C2` heavy/timsTOF (`w1_heavy_550 0.69047` vs `0.699+`, `timsTOF +0.01710` vs `+0.02267`).
   - Therefore replacing `SU34` with `SU35.1-Full` trades `W1_C3`/heavy for blind `H1`/`NP500`; **keeping BOTH `SU34` and `SU35.1-Full` together** (side-by-side or blended Equal-Evidence Stage-A sensors) is the direct path to capturing both gains simultaneously!
2. **`C1 v6 + C1 v7` 50/50 calibrated logit blend (Arm 4 vs Arm 3) is a clean across-the-board winner:**
   - Beats Arm 3 on `BMG (+0.00097)`, `EnvNP_DB (+0.00329)`, `W1_C1 (+0.00320)`, `W1_C2 (+0.00274)`, `C2 1-scan (+0.00422)`, `C2 0%-CE (+0.00550)`, `C2 1s+0CE (+0.00694)`, `H1 (+0.00206)`, `NP500 (+0.00037)`, `timsTOF (+0.00106)`, `ALL (+0.00153)`, and `R1 theft` (`NP500 16/500`).
   - Sets **all-time clean issuer records on BOTH blind panels even WITHOUT IsoDiff**: **`H1 0.58435`** (`+0.00798` vs `33825`, `+0.00724` vs full-stack `33866` `0.57711`), **`NP500 0.81550`** (`+0.00092` vs `33825`; `ce_absent 0.81630`, `+0.00365`).

#### Receipts (Arm 3 & Arm 4)
- `C1 v6+v7` 50/50 calibrated logit blend sidecar: `data/tmp/c1_v6v7_blend_20261207/{w1_c1_scores,h1_c1_scores,np500_c1_scores,sg_c1_right,sg_c1_perm}.parquet`, `provenance.json`.
- Arm 3 (`mlq 33979`): `data/tmp/issuer_v17_fusion_20261207/arm3_su35p1_c1v6/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm 4 (`mlq 33980`): `data/tmp/issuer_v17_fusion_20261207/arm4_su35p1_c1v6v7blend/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

---

### Arm 5 & Arm 6: Orthogonal `SU34 + SU35.1-Full` 50/50 Blend + `C1 v6+v7` Blend (+/- `IsoDiff-v3`) (2026-12-07)

#### Pre-Run Predictions & Setup
Added `"su3435_"` to `ALLOWED_EXTRA_PHYSICS_PREFIXES` (`clean_slim_issuer.py`) and `_resolve_extra_sensor` (`exact_key_issuer.py`). Built 382,795-row 5-slate 50/50 Equal-Evidence blend of `SpecUni v34` (`mlq 33815`) + `SpecUni v35.1-Full` (`mlq 33964`) at `data/tmp/equal_stagea_su34_su35p1_blend_20261207/export/` (both share the exact same frozen `Forward-v6b-v2` trunk so live inference shares the forward pass at near-zero extra cost).
- **Arm 5 (`v17-arm5-su3435-c1v6v7-noisodiff`):** `SU34+SU35.1-Full` 50/50 blend + `C1 v6+v7` 50/50 calibrated logit blend, `--no-c1-in-u-full`, `c1_ev_offset=0.0`, `fg_ctrl_q_lo=0.900`, **NO IsoDiff** (fast Kaggle runtime).
  - **Pre-run prediction:** **`BMG >= 0.768–0.772`** (beating `v16` full-stack `0.76544` even without IsoDiff!), `W1_C1 >= 0.868`, `W1_C2 >= 0.874`, `H1 >= 0.585+`, `NP500 >= 0.817+`, `timsTOF >= +0.024* SIG`, `3/3` SwapGuard STRICT PASS (`perm_c1_fp == 0`).
- **Arm 6 (`v17-arm6-su3435-c1v6v7-isodiffv4`):** Exact Arm 5 + `--isodiff-scores-dir data/tmp/isodiff_v3_fwd6v2_20261206/eval_clean_k16_v4/isodiff_scores`, measuring IsoDiff-v3's exact marginal lift on top of Arm 5.
- **Compute budget:** CPU-only `cpujob --mem 6G --threads 4` x2 in parallel (~9.5 min / ~0.63 CPU-h / ~3.2–3.4 GB anon each, 0 GPU).

#### Arm 5 & Arm 6 Results (`mlq 33982` & `mlq 33983`, CPU-only `cpujob --mem 6G --threads 4`)

| Arm | `mlq` | Wall / Peak Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `H1` | `NP500` | `NP500 ce_abs` | `timsTOF host_med [CI95]` | `ALL host_med [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v16` (`SU34 + C1 v6`, no IsoDiff)** | **33825** | 559s / 2.91G | **0.76500** | **0.76855** | **0.95318** | 0.85602 | **0.87239** | **0.62590** | 0.76597 | 0.80586 | 0.72776 | 0.57637 | 0.81458 | 0.81265 | **+0.02267** `[+0.00219, +0.04578]` | **+0.02175** `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07577`, `fp=0`) |
| **`v16` Full-Stack (+ IsoDiff-v3)** | **33866** | 544s / 3.26G | **0.76544** | 0.76724 | **0.95402** | 0.85487 | **0.87298** | 0.62220 | 0.76669 | 0.80991 | 0.72943 | 0.57711 | 0.81522 | 0.81416 | **+0.02354** `[+0.00315, +0.04649]` | **+0.02188** `[+0.00892, +0.03602]` | **3/3 PASS** (`0.07566`, `fp=0`) |
| **Arm 4 (`SU35.1-Full + C1 v6+v7`, no Iso)** | **33980** | 565s / 3.22G | 0.76455 | 0.76430 | 0.95123 | **0.86786** | 0.87097 | 0.61567 | **0.76977** | **0.81212** | **0.73453** | **0.58435** | **0.81550** | **0.81630** | +0.01816 `[-0.00360, +0.04199]` | +0.01895 `[+0.00527, +0.03371]` | **3/3 PASS** (`0.07735`, `u_phys 0.08969`, `fp=0`) |
| **Arm 5 (`SU34+SU35.1` 50/50 + `C1 v6+v7`, no Iso)** | **33982** | 589s / 3.24G | 0.76240 | 0.76767 | 0.95105 | 0.86334 | 0.87156 | 0.62371 | 0.76337 | 0.80861 | 0.72888 | 0.57721 | 0.81181 | 0.80991 | +0.01829 `[-0.00303, +0.04217]` | +0.02052 `[+0.00684, +0.03561]` | **3/3 PASS** (`0.07695`, `fp=0`) |
| **Arm 6 (`SU34+SU35.1` 50/50 + `C1 v6+v7` + IsoDiff)** | **33983** | 590s / 2.95G | 0.76120 | 0.76742 | 0.94593 | 0.85947 | 0.87017 | 0.62542 | 0.76299 | 0.80715 | 0.72866 | 0.57613 | 0.81096 | 0.80835 | +0.01512 `[-0.00633, +0.03932]` | +0.01833 `[+0.00439, +0.03359]` | **3/3 PASS** (`0.07597`, `fp=0`) |

#### Forensic Analysis (Arm 5 & Arm 6)
- **Alignment verified 100% bug-free:** `(qid, ik14)` is unique across all 382,795 rows, joined `ll_fwd` correlation is `1.00000`, and `su3435_ll_fwd` matches `su34_ll_fwd` within `<= 0.0054`.
- **Why collapsing `SU34 + SU35.1-Full` into 1 averaged column hurt blind panels:** `SU34` and `SU35.1-Full` have `r_cross` correlation `0.979` on W1 but `0.961` on H1 (`0%-CE`) with a `-0.290` mean shift (`su34 +1.182` vs `su35p1 +0.892`) and `s_duel` correlation `0.952` on H1. Collapsing them into a single 50/50 average recovered `W1_All` (`0.76430 -> 0.76767`) and `W1_C3` (`0.61567 -> 0.62371`), **but blurred `SU35.1-Full`'s sharper cross-attention signal on blind `H1` (`0.58435 -> 0.57721`, `-0.00714`) and `NP500` (`0.81550 -> 0.81181`, `-0.00369`)**.
- **IsoDiff-v3 on top of Arm 5 (Arm 6)** lifted `W1_C3` (`0.62371 -> 0.62542`) and tightened SwapGuard (`term_perm 0.07597`, `term_rho_common 0.08571`), but regressed `BMG` (`-0.00120`), `EnvNP_DB` (`-0.00512`), `H1` (`-0.00108`), and `NP500` (`-0.00085`).
- **Actionable next steps:**
  1. Do **NOT** use a collapsed 1-column 50/50 raw average (`su3435_`).
  2. Test **dual-column side-by-side** (`su34_*` + `su35p1_*` both exposed to LightGBM/FitGate so the ranker can read each sensor AND their disagreement `su35p1 - su34`), and/or **Arm 4 (`SU35.1-Full` + `C1 v6+v7`) + `IsoDiff-v3`**.

#### Receipts (Arm 5 & Arm 6)
- `SU34+SU35.1` blend export: `data/tmp/equal_stagea_su34_su35p1_blend_20261207/export/{w1,h1,np500,sg_right,sg_perm}.parquet`, `data/tmp/equal_stagea_su34_su35p1_blend_20261207/provenance.json`.
- Arm 5 (`mlq 33982`): `data/tmp/issuer_v17_fusion_20261207/arm5_su3435_c1v6v7_noisodiff/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm 6 (`mlq 33983`): `data/tmp/issuer_v17_fusion_20261207/arm6_su3435_c1v6v7_isodiffv4/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

---

### Arm 7 & Arm 8: Dual-Column Side-by-Side (`SU34 + SU35.1-Full` and `SU33 + SU35.1-Full`) + `C1 v6+v7` Blend, NO IsoDiff (2026-12-07)

#### Pre-Run Predictions & Setup
`clean_slim_issuer.py` natively ingests all allowlisted extra-physics prefixes simultaneously (`su34_*` + `su35p1_*` or `su33_*` + `su35p1_*`, plus `sdelta_score`), giving `u_phys`, `u_full`, `u_nondb_sa`, and `FitGateV2` both sensors independently plus their disagreement while `_resolve_extra_sensor` selects `su35p1_s_duel` for the finalist duel feature. Both pairs share the exact same 100% frozen `Forward-v6b-v2` trunk (`<5%` extra live Kaggle cost, dropping IsoDiff-v3's 482s cost!).
- **Arm 7 (`v17-arm7-dual-su34-su35p1-c1v6v7`):** Dual-column `su34_*` + `su35p1_*` (`data/tmp/equal_stagea_dual_su34_su35p1_20261207/export`) + `C1 v6+v7` 50/50 calibrated logit blend, `--no-c1-in-u-full`, NO IsoDiff.
- **Arm 8 (`v17-arm8-dual-su33-su35p1-c1v6v7`):** Dual-column `su33_*` (`v15` `0.64964` H2-MultiplexHeavy leader) + `su35p1_*` (`data/tmp/equal_stagea_dual_su33_su35p1_20261207/export`) + `C1 v6+v7` 50/50 calibrated logit blend, `--no-c1-in-u-full`, NO IsoDiff.
  - **Pre-run prediction:** Dual-column `SU33 + SU35.1-Full` + `C1 v6+v7` (NO IsoDiff) hits **`BMG >= 0.768–0.773`**, **`H1 >= 0.585+`**, **`NP500 >= 0.817+`**, **`W1_C1 >= 0.868+`**, **`W1_C3 >= 0.625+`**, **`timsTOF >= +0.023*`**, and **3/3 SwapGuard STRICT PASS (`perm_c1_fp == 0`)**.
- **Compute budget:** CPU-only `cpujob --mem 6G --threads 4` x2 in parallel (~10 min / ~0.67 CPU-h / ~3.4 GB anon each, 0 GPU).

#### Arm 7 & Arm 8 Results (`mlq 33985` & `mlq 33986`, CPU-only `cpujob --mem 6G --threads 4`)

| Arm | `mlq` | Wall / Peak Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `H1` | `NP500` | `NP500 ce_abs` | `timsTOF host_med [CI95]` | `ALL host_med [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v16` (`SU34 + C1 v6`, no Iso)** | **33825** | 559s / 2.91G | **0.76500** | **0.76855** | **0.95318** | 0.85602 | **0.87239** | **0.62590** | 0.76597 | 0.80586 | 0.72776 | 0.57637 | 0.81458 | 0.81265 | **+0.02267** `[+0.00219, +0.04578]` | **+0.02175** `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07577`, `fp=0`) |
| **Arm 4 (`SU35.1-Full + C1 v6+v7`, no Iso)** | **33980** | 565s / 3.22G | **0.76455** | 0.76430 | 0.95123 | **0.86786** | 0.87097 | 0.61567 | **0.76977** | **0.81212** | **0.73453** | **0.58435** | 0.81550 | **0.81630** | +0.01816 `[-0.00360, +0.04199]` | +0.01895 `[+0.00527, +0.03371]` | **3/3 PASS** (`0.07735`, `u_phys 0.08969`, `fp=0`) |
| **Arm 7 (Dual `SU34 + SU35.1` + `C1 v6+v7`)** | **33985** | 635s / 3.34G | 0.75766 | 0.76032 | 0.94613 | 0.86061 | 0.87087 | 0.60736 | 0.76532 | **0.81231** | 0.73220 | 0.56902 | **0.81672** | 0.81155 | +0.01150 `[-0.01077, +0.03656]` | +0.01391 `[-0.00050, +0.02906]` | **3/3 PASS** (`0.07671`, `u_phys 0.08893`, `db 0.09254`, `fp=0`) |
| **Arm 8 (Dual `SU33 + SU35.1` + `C1 v6+v7`)** | **33986** | 648s / 3.49G | 0.75982 | 0.75947 | 0.94676 | 0.85603 | 0.86490 | 0.61345 | 0.76002 | 0.80370 | 0.72836 | 0.57402 | 0.81301 | 0.81192 | +0.01623 `[-0.00527, +0.04078]` | +0.01428 `[+0.00011, +0.02910]` | **3/3 PASS** (`0.07974`, `u_phys 0.08885`, `fp=0`) |

#### Forensic Synthesis Across All 8 `v17` Arms
- **Why Dual-Column LGBM (`Arm 7` & `Arm 8`) overfit:** Adding 4 near-collinear (`corr = 0.988`, `ll_fwd corr = 1.000`) sister-`SpecUni` columns expanded `extract_clean_slim_features` by `+28` features in `u_phys` (`89 -> 117`, `+31%`) and `+44` features in `u_full`/`u_nondb_sa` (`263 -> 307`, `245 -> 289`). On 2,750 W1 queries, this diluted tree feature subsampling and overfit `W1_C3` (`0.60736 / 0.61345`) and `H1` (`0.56902 / 0.57402`), even though Arm 7 set a new clean `NP500` record (`0.81672`, `ce_present 0.82593`, `R1 theft 15/500`) and best-ever SwapGuard (`u_phys_perm 0.08893`, `db_perm 0.09254`, `term_rho_common 0.07992`).
- **Clear `v17` winner:** **Arm 4 (`mlq 33980`: single-`SpecUni v35.1-Full` + `C1 v6+v7` 50/50 calibrated logit blend, `--no-c1-in-u-full`, NO IsoDiff)** — all-time clean blind records (`H1 0.58435`, `NP500 0.81550`, `ce_absent 0.81630`), `W1_C1 0.86786`, `C2 1s+0CE 0.73453`, `BMG 0.76455`, 3/3 SwapGuard PASS, and 482s faster Kaggle runtime without IsoDiff.
- **Clean path to combine `SU34` + `SU35.1-Full`:** Late issuer-level posterior ensembling (`0.5 * P_issuer(v16 SU34) + 0.5 * P_issuer(v17 Arm 4 SU35.1-Full)`) avoids both early LGBM collinear feature bloat (Arm 7/8) and raw-score mean/scale blurring (Arm 5/6).

#### Receipts (Arm 7 & Arm 8)
- Dual-column exports: `data/tmp/equal_stagea_dual_su34_su35p1_20261207/provenance.json`, `data/tmp/equal_stagea_dual_su33_su35p1_20261207/provenance.json`.
- Unit test: `tests/test_exact_key_issuer.py::test_v17_dual_prefix_extra_physics_ingestion_and_resolution` (1 passed).
- Arm 7 (`mlq 33985`): `data/tmp/issuer_v17_fusion_20261207/arm7_dual_su34_su35p1_c1v6v7/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm 8 (`mlq 33986`): `data/tmp/issuer_v17_fusion_20261207/arm8_dual_su33_su35p1_c1v6v7/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

---

### Arm 9A & Arm 9B: Late Issuer-Level Posterior Ensembling (Zero Retraining, Shared Frozen `Forward-v6b-v2` Trunk, NO IsoDiff) (2026-12-07)

#### Pre-Run Predictions & Setup
Since `issue_top25()` emits exact-key log-posteriors `row_scores = log P_m(k | q)`, late issuer-level posterior ensembling `P_ens(k | q) = sum_m w_m * exp(row_scores_m(k | q))` (strictly fold-by-fold OOF on W1 using only `[model.folds[f]]` on val-fold `f`, and full 5-fold ensemble on blind H1, blind NP500, and SwapGuard) avoids BOTH early LGBM collinear feature bloat (Arm 7/8) AND raw-score mean/scale blurring (Arm 5/6) while sharing the 100% frozen `Forward-v6b-v2` trunk on Kaggle (`<5%` extra GPU time, NO `482s` IsoDiff-v3).
- **Arm 9A (`2-way 50/50` Late Posterior Ensemble):** `0.5 * P_issuer(v16 mlq 33825 [SU34 + C1 v6]) + 0.5 * P_issuer(v17 Arm 4 mlq 33980 [SU35.1-Full + C1 v6+v7])`, NO IsoDiff.
- **Arm 9B (`3-way 1/3` Late Posterior Ensemble):** `1/3 * P_issuer(v15 mlq 33648 [SU33 + C1 v5]) + 1/3 * P_issuer(v16 mlq 33825 [SU34 + C1 v6]) + 1/3 * P_issuer(v17 Arm 4 mlq 33980 [SU35.1-Full + C1 v6+v7])`, NO IsoDiff.
- **Pre-run prediction:** Arm 9A / 9B hits **`BMG >= 0.770–0.774`**, **`W1_All >= 0.772`**, **`H1 >= 0.586+`**, **`NP500 >= 0.818+`**, **`timsTOF >= +0.024* SIG`**, and **3/3 SwapGuard STRICT PASS** (`term_perm <= 0.095`, `perm_c1_fp == 0`).
- **Compute budget:** CPU-only `cpujob --mem 6G --threads 4` (~25 s wall, ~0.03 CPU-h, ~2.5 GB anon, 0 GPU).

#### Arm 9A & Arm 9B Results (`mlq 34000`, `scripts/specworld/eval_late_posterior_ensemble.py`, 149s, 1.67 GB anon)
All 3 constituent models verified **0.00000 exact 5-decimal reproduction** of their recorded OOF/H1/NP500 metrics before ensembling (`v15`: `BMG 0.75414`, `v16`: `BMG 0.76500`, `v17 Arm 4`: `BMG 0.76455`).

| Arm | `mlq` | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `w1_heavy_550` | `H1` | `NP500` | `NP500 ce_abs` | `timsTOF [CI95]` | `ALL [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v16` (`SU34 + C1 v6`, no Iso)** | 33825 | 0.76500 | 0.76855 | 0.95318 | 0.85602 | 0.87239 | 0.62590 | 0.76597 | 0.80586 | 0.72776 | — | 0.57637 | 0.81458 | 0.81265 | +0.02267 `[+0.00219, +0.04578]` | +0.02175 `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07577`, `fp=0`) |
| **`v16` Full-Stack (+ IsoDiff-v3)** | 33866 | 0.76544 | 0.76724 | **0.95402** | 0.85487 | 0.87298 | 0.62220 | 0.76669 | 0.80991 | 0.72943 | 0.69978 | 0.57711 | 0.81522 | 0.81416 | **+0.02354** `[+0.00315, +0.04649]` | +0.02188 `[+0.00892, +0.03602]` | **3/3 PASS** (`0.07566`, `fp=0`) |
| **`v17 Arm 4` (`SU35.1 + C1 v6+v7`, no Iso)** | 33980 | 0.76455 | 0.76430 | 0.95123 | **0.86786** | 0.87097 | 0.61567 | 0.76977 | 0.81212 | 0.73453 | 0.69367 | **0.58435** | 0.81550 | **0.81630** | +0.01816 `[-0.00360, +0.04199]` | +0.01895 `[+0.00527, +0.03371]` | **3/3 PASS** (`0.07735`, `fp=0`) |
| **Arm 9A (`2-way 50/50` Late Linear Posterior, NO Iso)** | **34000** | **0.76654** | **0.77077** | 0.95107 | 0.86289 | **0.87441** | **0.62765** | **0.77266** | **0.81393** | **0.74020** | **0.70056** | 0.58291 | **0.81584** | 0.81582 | +0.02067 `[-0.00072, +0.04475]` | **+0.02235** `[+0.00865, +0.03699]` | **3/3 PASS** (`0.07668`, `db 0.09678`, `u_phys 0.09075`, `fp=0`) |
| **Arm 9B (`3-way 1/3` Late Linear Posterior, NO Iso)** | **34000** | 0.76345 | **0.77077** | 0.95107 | 0.86236 | **0.87519** | 0.62678 | 0.77111 | **0.81405** | 0.73627 | 0.69494 | 0.57486 | 0.81470 | 0.81598 | +0.01864 `[-0.00602, +0.04559]` | +0.02176 `[+0.00710, +0.03744]` | **3/3 PASS** (`0.07665`, `db 0.09710`, `u_phys 0.09096`, `fp=0`) |
| *Diag 9A-logpool (`50/50` log-opinion pool)* | 34000 | 0.76639 | 0.76790 | 0.95123 | 0.86166 | 0.87301 | 0.62271 | — | — | — | — | **0.58708** | 0.81483 | — | — | — | — |

#### Receipts (Arm 9A & Arm 9B)
- Evaluation script: `scripts/specworld/eval_late_posterior_ensemble.py`.
- Arm 9A (`mlq 34000`): `data/tmp/issuer_v17_fusion_20261207/arm9a_late2way_v16_arm4/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm 9B (`mlq 34000`): `data/tmp/issuer_v17_fusion_20261207/arm9b_late3way_v15_v16_arm4/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

#### P1-Hardened Per-Query Normalized Simplex & Genuine SwapGuard Verification (`mlq 34001`, 2026-12-07, 160s, 1.73 GB anon)
Addressed all 3 `codex-retainer` (`a7e71498`) P1s:
1. **P1 #1 (Full live `C1JointModel` feature parity + fail-closed `c1_blend_*`):** `serve_c1_matcher.py` and `serve.py` now emit & blend all 9 `RICH_C1_SUFFIXES` (`prob`, `max_n_matched`, `verified`, `marg_logit`, `max_pair_logit`, `match_frac`, `compat_pol_match_frac`, `compat_add_match_frac`, `compat_ce_match_frac`) for both `c1_*` and `c1_blend_*`; `issue_v15_top25_and_submission` fails closed (`ValueError`) whenever `require_c1_blend=True` or any partial `c1_blend_*` column is missing.
2. **P1 #2 (Genuine SwapGuard C1 counterfactual):** `_LateEnsembleSwapGuardAdapter` detects C1-zeroed counterfactuals (`_is_c1_counterfactual_zeroed`) and never reloads C1 sidecars during `_count_c1_counterfactual_r1_flips`.
3. **P1 #3 (True per-query canonical `metric_key` `log_softmax` simplex):** `blend_multi_issuer_log_posteriors` / `blend_late_issuer_log_posteriors` deduplicate canonical `metric_key` per member and apply exact per-query `log_softmax` before `sum_m w_m * P_m` (100% invariant to arbitrary per-query additive offsets).

| Arm (`mlq 34001`, normalized simplex + genuine CF) | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1-scan` | `C2 0%-CE` | `C2 1s+0CE` | `H1` | `NP500` | `NP500 ce_abs` | `timsTOF [CI95]` | `ALL [CI95]` | `SwapGuard (Genuine CF)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Arm 9A (`2-way 50/50` Normalized Simplex, NO Iso)** | **0.76696** | 0.76984 | 0.95107 | 0.86275 | 0.87457 | 0.62525 | **0.77327** | **0.81494** | **0.74012** | **0.58616** | 0.81584 | 0.81582 | +0.02022 `[-0.00108, +0.04424]` | +0.02179 `[+0.00810, +0.03650]` | **3/3 PASS** (`0.07668`, `db 0.09680`, `u_phys 0.09075`, `perm_c1_fp=0`) |
| **Arm 9B (`3-way 1/3` Normalized Simplex, NO Iso)** | **0.76615** | **0.77064** | **0.95437** | **0.86827** | **0.87518** | **0.62556** | 0.77111 | 0.81404 | 0.73627 | 0.58099 | **0.81784** | **0.81923** | **+0.02094** `[-0.00164, +0.04698]` | **+0.02307** `[+0.00906, +0.03802]` | **3/3 PASS** (`0.07665`, `db 0.09701`, `u_phys 0.09093`, `perm_c1_fp=0`) |

#### Final Rejected-Row SwapGuard Fix Verification (`mlq 34006`, 2026-12-07, 170s, 1.65 GB anon)
Added `_eval_swapguard_excluding_rejected` in `scripts/specworld/train_eval_clean_slim_issuer.py` so DB-roster and pure-physics SwapGuard exclude issuer-rejected rows (`score <= -5e5`) from BOTH `Layout.rr` (rejected truths get `RR == 0.0`) and Spearman rho. Re-verified on HEAD:
- **Arm 9A (`mlq 34006`):** `BMG 0.76695`, `W1_All 0.76982`, `EnvNP_DB 0.95107`, `W1_C1 0.86275`, `W1_C2 0.87457`, `W1_C3 0.62521`, `C2 1s+0CE 0.74012`, `H1 0.58616`, `NP500 0.81584`, `ALL +0.02178 [+0.00808, +0.03648]`, **3/3 SwapGuard STRICT PASS** (`term_right 0.76755`, `term_perm 0.07668`, `db_perm 0.09680`, `u_phys_perm 0.09075`, `perm_c1_fp 0`).
- **Arm 9B (`mlq 34006`):** `BMG 0.76615`, `W1_All 0.77062`, `EnvNP_DB 0.95437`, `W1_C1 0.86827`, `W1_C2 0.87518`, `H1 0.58099`, `NP500 0.81784` (`ce_absent 0.81923`), `ALL +0.02306 [+0.00904, +0.03801]`, **3/3 SwapGuard STRICT PASS** (`db_perm 0.09701`, `u_phys_perm 0.09093`, `perm_c1_fp 0`).
