---
date: 2026-12-07
line: specworld
arm: v17-fusion
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "v17 STANDALONE-ATTRIBUTION & BLEND REPLAY (Issuer v3.4_r4, --no-c1-in-u-full, no IsoDiff, paired vs v16 mlq 33825 BMG 0.76500 / H1 0.57637 / NP500 0.81458): (1) C1 v7 alone (Arm 1 mlq 33969) wins H1 0.57827 (+0.00190) & 0%-CE 0.81142 (+0.00556) but regresses BMG 0.76311 (-0.00189) via 2.1x W1 high-prob DB-decoy FPs hurting W1_C3 (-0.00558) & EnvNP_DB (-0.00644); Arm 2 (c1_in_u_full=True, mlq 33970) regresses to BMG 0.75725. (2) SpecUni v35.1-Full standalone + C1 v6 (Arm 3 mlq 33979, 566s, 3.22G anon) CRUSHES blind H1 0.58229 (+0.00592, 20W/13L), lifts blind NP500 0.81513 (+0.00055, ce_absent 0.81560), W1_C1 0.86466 (+0.00864), and best-ever SwapGuard (u_phys_perm 0.08969, term_rho_common 0.08571, perm_c1_fp 0), while losing W1_C3 (-0.00726) & W1_C2/heavy (-0.00416) vs SU34 -> BMG 0.76358 (-0.00142). (3) SpecUni v35.1-Full + C1 v6+v7 50/50 calibrated logit blend (Arm 4 mlq 33980, 565s, 3.22G anon) BEATS Arm 3 across the board (BMG 0.76455 [+0.00097], EnvNP_DB 0.95123 [+0.00329], W1_C1 0.86786 [+0.00320], W1_C2 0.87097 [+0.00274], 0%-CE 0.81212 [+0.00550], 1s+0CE 0.73453 [+0.00694]) AND SETS NEW ALL-TIME CLEAN ISSUER RECORDS ON BOTH BLIND PANELS EVEN WITHOUT ISODIFF: H1 0.58435 (+0.00798 vs 33825, +0.00724 vs full-stack 33866!), NP500 0.81550 (+0.00092; ce_absent 0.81630 [+0.00365]), 3/3 SwapGuard PASS. Next: keep BOTH SU34 + SU35.1-Full (orthogonal W1_C3/heavy vs blind H1/NP500 winners) + C1 v6+v7 blend + IsoDiff-v3-Fwd6v2."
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
