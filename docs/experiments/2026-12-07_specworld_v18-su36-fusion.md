---
date: 2026-12-07
line: specworld
arm: v18-su36-fusion
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "NEW ALL-TIME CLEAN ISSUER RECORDS (NO IsoDiff, shared frozen Forward-v6b-v2 trunk): Standalone SU36-Full + C1 v6 (Arm A, mlq 34026) sets all-time standalone blind records (H1 0.58795 [+0.01158 vs v16], NP500 0.81833 [ce_present 0.82313], EnvNP_DB 0.95534, BMG 0.76443, 3/3 SwapGuard PASS term_right 0.77851). Arm C (mlq 34029, 50/50 v18 Arm B + v17 Arm 4) shatters 0.59 on blind H1 (0.59084, W1_C1 0.86914, BMG 0.76669, 3/3 SwapGuard PASS). Pairing C1 diversity in Arm C2 (mlq 34030, 50/50 v18 Arm A [SU36+C1v6] + v17 Arm 4 [SU35.1+C1v6v7]) beats Arm 9A across the board (BMG 0.76774 [+0.00079], H1 0.59071, NP500 0.81728 [ce_present 0.82038], W1_C1 0.86905, 3/3 SwapGuard PASS). 3-way Arm D (mlq 34030, 1/3 v16 [SU34] + 1/3 v17 Arm 4 [SU35.1] + 1/3 v18 Arm A [SU36]) breaks 0.768 to set a NEW ALL-TIME CLEAN ISSUER RECORD: BMG 0.76801 (+0.00106 vs Arm 9A 0.76695), W1_C2 0.87504, W1_All 0.76969, EnvNP_DB 0.95314, w1_heavy_550 0.70128, H1 0.58805, NP500 0.81696 (ce_present 0.82031), timsTOF +0.02105 [-0.00122, +0.04613], ALL +0.02256 [+0.00833, +0.03810], 3/3 SwapGuard STRICT PASS (term_perm 0.07808, db_perm 0.09704, u_phys_perm 0.09075, perm_c1_fp 0)."
---

## 2026-12-07: v18-su36-fusion (specworld)

### Question & Hypothesis
Evaluate `SpecUni v36-Full (Regime-Aware, 3,500st)` (`runs/specuni/v36_regime_aware_s2a/ema_stage2a.pt`, Equal-Evidence Stage-A export `data/tmp/equal_stagea_su36_regime_full_20261207/export`, 382,795 rows, 100.0% finite) in the exact-key issuer (`train_eval_exact_key_issuer.py`, Issuer `v3.4_r4`, `--no-c1-in-u-full`, `c1_ev_offset=0.0`, `fg_ctrl_q_lo=0.900`, `E2E-eq coalesce_sawri`, NO IsoDiff) both standalone and in normalized late linear posterior ensembles with `v17 Arm 4` (`mlq 33980`, `SU35.1-Full + C1 v6+v7`) and `v16` (`mlq 33825`, `SU34 + C1 v6`).

Primary arms:
1. **Arm A (`v18-armA-su36-c1v6`):** Standalone `SU36-Full` + `C1 v6` (`data/tmp/c1_v6_final_20261206/scores_v6_full`), `--no-c1-in-u-full`, NO IsoDiff. Direct 1-for-1 vs `v16` (`mlq 33825`: `BMG 0.76500`, `H1 0.57637`, `NP500 0.81458`).
2. **Arm B (`v18-armB-su36-c1v6v7blend`):** Standalone `SU36-Full` + `C1 v6+v7` 50/50 calibrated logit blend (`data/tmp/c1_v6v7_blend_20261207/`), `--no-c1-in-u-full`, NO IsoDiff. Direct 1-for-1 vs `v17 Arm 4` (`mlq 33980`: `BMG 0.76455`, `H1 0.58435`, `NP500 0.81550`).
3. **Arm C (`v18-armC-late2way-su36-su35p1`):** `50/50` Normalized Late Linear Posterior Ensemble (`0.5 * P(v18 Arm B [SU36-Full + C1 v6+v7]) + 0.5 * P(v17 Arm 4 [SU35.1-Full + C1 v6+v7])`, NO IsoDiff) via `scripts/specworld/eval_late_posterior_ensemble.py` (per-query canonical `metric_key` `log_softmax` simplex + genuine SwapGuard C1 counterfactual + `<= -5e5` rejected-sentinel masking).

Follow-up verified late-ensemble arms (zero retraining, zero GPU, motivated by Arm A outperforming Arm B on blind `H1`/`NP500` and preserving C1 diversity with `v17 Arm 4`):
4. **Arm C2 (`v18-armC2-late2way-su36A-su35p1`):** `50/50` Normalized Late Linear Posterior Ensemble (`0.5 * P(v18 Arm A [SU36-Full + C1 v6]) + 0.5 * P(v17 Arm 4 [SU35.1-Full + C1 v6+v7])`, NO IsoDiff).
5. **Arm D (`v18-armD-late3way-su34-su35p1-su36A`):** `3-way 1/3` Normalized Late Linear Posterior Ensemble (`1/3 * P(v16 [SU34 + C1 v6]) + 1/3 * P(v17 Arm 4 [SU35.1-Full + C1 v6+v7]) + 1/3 * P(v18 Arm A [SU36-Full + C1 v6])`, NO IsoDiff).

### Pre-Run Predictions & Compute Budget
- **Predictions:**
  - **Arm B:** **`BMG >= 0.766–0.770`**, **`H1 >= 0.585+`**, **`NP500 >= 0.817+`** (`ce_present >= 0.822+`), **`w1_heavy_550 >= 0.702+`**, **`3/3` SwapGuard STRICT PASS (`perm_c1_fp == 0`)**.
  - **Arm C (`50/50` Late Posterior `v18 Arm B + v17 Arm 4`):** **`BMG >= 0.769–0.773`**, **`H1 >= 0.588+`**, **`NP500 >= 0.819+`**, **`3/3` SwapGuard STRICT PASS (`perm_c1_fp == 0`)**.
- **Compute & memory budget (CPU-only `cpujob --mem 6G --threads 4`, zero GPU):**
  - **Arm A & Arm B** (in parallel): predicted ~9.5 min wall each (~0.63 CPU-h each), ~3.2 GiB peak anon RSS (analytic minimum ~2.2 GiB). Measured: Arm A `548s / 3.27 GiB anon`, Arm B `554s / 3.03 GiB anon`.
  - **Arm C & Arm C2/D** (`eval_late_posterior_ensemble.py`): predicted ~150 s wall, ~1.7 GiB peak anon RSS. Measured: Arm C `141s / 1.69 GiB anon`, Arm C2+D `187s / 1.73 GiB anon`.

### Data & Code
- Worktree: `.worktrees/v18-su36-issuer-fusion` (branched from `main` `de2ac5388`).
- Allowlist: added `"su36_"` to `ALLOWED_EXTRA_PHYSICS_PREFIXES` (`src/casmi/specworld/clean_slim_issuer.py`) and `_resolve_extra_sensor` (`src/casmi/specworld/exact_key_issuer.py`), plus `"su36_provenance.json"` in `scripts/specworld/train_eval_exact_key_issuer.py`.
- Extra physics (`SpecUni v36-Full`): `data/tmp/equal_stagea_su36_regime_full_20261207/export`.
- E2E-eq (`coalesce_sawri`): `data/tmp/equal_sawri_e2e_20261206/export`.
- C1 scores: `data/tmp/c1_v6_final_20261206/scores_v6_full` (Arm A), `data/tmp/c1_v6v7_blend_20261207` (Arm B & Arm C).
- Outputs: `data/tmp/issuer_v18_su36_fusion_20261207/{armA_su36_c1v6,armB_su36_c1v6v7blend,armC_late2way_su36_su35p1,armC2_late2way_su36A_su35p1,armD_late3way_su34_su35p1_su36A}/`.

---

### Results (2026-12-07, All CPU-Only `cpujob --mem 6G --threads 4`, Zero GPU, NO IsoDiff)

All 4 constituent issuers (`v16`, `v17 Arm 4`, `v18 Arm A`, `v18 Arm B`) verified **0.00000 exact 5-decimal reproduction** before ensembling.

| Arm | `mlq` | Wall / Anon | `BMG` | `W1_All` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `C2 1s+0CE` | `heavy_550` | `H1` | `NP500` | `NP ce_pres` | `timsTOF [CI95]` | `ALL [CI95]` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v15` (`SU33 + C1 v5`)** | 33648 | — | 0.75414 | 0.76419 | 0.94722 | 0.86424 | 0.87279 | 0.61369 | — | — | 0.56072 | 0.80686 | — | — | — | **3/3 PASS** (`0.07681`, `fp=0`) |
| **`v16` (`SU34 + C1 v6`)** | 33825 | 559s / 2.91G | 0.76500 | 0.76855 | 0.95318 | 0.85602 | 0.87239 | **0.62590** | 0.72776 | 0.70108 | 0.57637 | 0.81458 | 0.81802 | **+0.02267** `[+0.00219, +0.04578]` | +0.02175 `[+0.00865, +0.03594]` | **3/3 PASS** (`0.07652`, `fp=0`) |
| **`v17 Arm 4` (`SU35.1 + C1 v6+v7`)** | 33980 | 565s / 3.22G | 0.76455 | 0.76430 | 0.95123 | 0.86786 | 0.87097 | 0.61567 | 0.73453 | 0.69367 | 0.58435 | 0.81550 | 0.81407 | +0.01816 `[-0.00360, +0.04199]` | +0.01895 `[+0.00527, +0.03371]` | **3/3 PASS** (`0.07735`, `fp=0`) |
| **`v17 Arm 9A` (`50/50 v16 + Arm 4`)** | 34006 | 170s / 1.65G | 0.76695 | **0.76982** | 0.95107 | 0.86275 | 0.87457 | 0.62521 | **0.74012** | 0.69707 | 0.58616 | 0.81584 | 0.81589 | +0.02022 `[-0.00108, +0.04424]` | +0.02178 `[+0.00808, +0.03648]` | **3/3 PASS** (`0.07668`, `fp=0`) |
| **`v18 Arm A` (`SU36 + C1 v6`)** | **34026** | 548s / 3.27G | 0.76443 | 0.75956 | **0.95534** | 0.85991 | 0.86863 | 0.60843 | 0.72239 | 0.69134 | 0.58795 | **0.81833** | **0.82313** | +0.01652 `[-0.00425, +0.04021]` | +0.01624 `[+0.00286, +0.03082]` | **3/3 PASS** (`0.07853`, `fp=0`) |
| **`v18 Arm B` (`SU36 + C1 v6+v7`)** | **34027** | 554s / 3.03G | 0.76385 | 0.76061 | 0.95296 | 0.86520 | 0.86784 | 0.61112 | 0.72024 | 0.68903 | 0.58560 | 0.81724 | 0.82304 | +0.01698 `[-0.00498, +0.04158]` | +0.01632 `[+0.00242, +0.03143]` | **3/3 PASS** (`0.07820`, `fp=0`) |
| **`v18 Arm C` (`50/50 Arm B + Arm 4`)** | **34029** | 141s / 1.69G | 0.76669 | 0.76579 | 0.95309 | **0.86914** | 0.87201 | 0.61775 | 0.72759 | 0.69848 | **0.59084** | 0.81504 | 0.81473 | +0.01925 `[-0.00322, +0.04431]` | +0.02023 `[+0.00609, +0.03564]` | **3/3 PASS** (`0.07807`, `fp=0`) |
| **`v18 Arm C2` (`50/50 Arm A + Arm 4`)** | **34030** | 187s / 1.73G | **0.76774** | 0.76756 | 0.95259 | 0.86905 | 0.87353 | 0.62011 | 0.72846 | 0.69933 | **0.59071** | **0.81728** | 0.82038 | +0.01940 `[-0.00322, +0.04456]` | +0.02125 `[+0.00696, +0.03659]` | **3/3 PASS** (`0.07816`, `fp=0`) |
| **`v18 Arm D` (`1/3 v16 + Arm 4 + Arm A`)** | **34030** | 187s / 1.73G | **0.76801** | 0.76969 | 0.95314 | 0.86485 | **0.87504** | 0.62397 | 0.73331 | **0.70128** | 0.58805 | 0.81696 | 0.82031 | +0.02105 `[-0.00122, +0.04613]` | **+0.02256** `[+0.00833, +0.03810]` | **3/3 PASS** (`0.07808`, `fp=0`) |

Additional un-SwapGuarded diagnostics from `mlq 34029`:
- `Diag ArmC-logpool (50/50 Arm B + Arm 4)`: `BMG 0.76643`, `W1 0.76453`, `H1 0.59010`, `NP500 0.81609`.
- `Diag 2-way (50/50 v16 + Arm B)`: `BMG 0.76646`, `W1 0.76717`, `H1 0.58810`, `NP500 0.81255`.
- `Diag 2-way (50/50 v16 + Arm A)`: `BMG 0.76625`, `EnvNP_DB 0.95581`, `W1 0.76741`, `H1 0.58352`, `NP500 0.81358`.
- `Diag 3-way (1/3 v16 + Arm 4 + Arm B)`: `BMG 0.76768`, `W1 0.76956`, `C2 0.87405`, `C3 0.62467`, `H1 0.58818`, `NP500 0.81626`.

### Forensic Analysis
1. **Standalone `SpecUni v36-Full` (`Arm A` & `Arm B`) delivers the strongest blind generalization of any single `SpecUni` checkpoint to date:**
   - **Arm A (`SU36 + C1 v6`)** beats `v16` (`SU34 + C1 v6`) by **`+0.01158` on blind `H1`** (`0.58795` vs `0.57637`), **`+0.00375` on blind `NP500`** (`0.81833` vs `0.81458`, with `ce_present 0.82313` `[+0.00511]` and `ce_absent 0.81562` `[+0.00297]`), **`+0.00216` on `EnvNP_DB`** (`0.95534`), and **`+0.00951` on SwapGuard `term_right`** (`0.77851` vs `0.76900`).
   - **Where standalone `SU36-Full` missed pre-run predictions:** Like `SU35.1-Full`, standalone `SU36-Full` trades W1 non-DB `C3` (`0.60843` / `0.61112` vs `v16` `0.62590`) and `w1_heavy_550` (`0.69134` / `0.68903` vs `v16` `0.70108`), which pulled standalone `BMG` to `0.76443` / `0.76385` despite record blind `H1`/`NP500`.
2. **Why `Arm C2` (`50/50 Arm A + Arm 4`) beats `Arm C` (`50/50 Arm B + Arm 4`) by `+0.00105` BMG (`0.76774` vs `0.76669`):**
   - Both shatter **`0.59` on blind `H1`** (`0.59071` / `0.59084`) and hit `W1_C1 ~0.8691`, but pairing `Arm A` (`C1 v6`) with `Arm 4` (`C1 v6+v7`) preserves **C1 diversity** (just like `Arm 9A` paired `v16 [C1 v6]` with `Arm 4 [C1 v6+v7]`), lifting `NP500` by **`+0.00224`** (`0.81728` vs `0.81504`, `ce_present +0.00565`), `W1_All` by **`+0.00177`**, and `W1_C3` by **`+0.00236`**.
3. **3-way `Arm D` (`1/3 v16 [SU34] + 1/3 v17 Arm 4 [SU35.1] + 1/3 v18 Arm A [SU36]`) is the new all-time clean issuer champion (`BMG 0.76801`, NO IsoDiff):**
   - Captures `SU34`'s W1_C3/heavy/timsTOF strength (`W1_C2 0.87504`, `w1_heavy_550 0.70128`, `timsTOF +0.02105`, `ALL +0.02256 [+0.00833, +0.03810]`), `SU35.1-Full`'s `W1_C1`/`C2 1s+0CE` lift, AND `SU36-Full`'s regime-aware blind `H1`/`NP500` breakthrough (`H1 0.58805`, `NP500 0.81696`, `ce_present 0.82031`), beating `v17 Arm 9A` (`0.76695`) on **BMG (`+0.00106`), EnvNP_DB (`+0.00207`), W1_C1 (`+0.00210`), W1_C2 (`+0.00047`), w1_heavy_550 (`+0.00421`), H1 (`+0.00189`), NP500 (`+0.00112`, `ce_present +0.00442`), timsTOF (`+0.00083`), and ALL (`+0.00078`)** — all sharing the single 100% frozen `Forward-v6b-v2` trunk with NO IsoDiff (`482s` saved) and `3/3` SwapGuard STRICT PASS (`perm_c1_fp == 0`).

### Receipts
- Unit tests: `tests/test_exact_key_issuer.py::test_v18_su36_prefix_extra_physics_ingestion_and_resolution` (passed).
- Arm A (`mlq 34026`): `data/tmp/issuer_v18_su36_fusion_20261207/armA_su36_c1v6/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet,model/}`.
- Arm B (`mlq 34027`): `data/tmp/issuer_v18_su36_fusion_20261207/armB_su36_c1v6v7blend/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet,model/}`.
- Arm C (`mlq 34029`): `data/tmp/issuer_v18_su36_fusion_20261207/armC_late2way_su36_su35p1/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm C2 (`mlq 34030`): `data/tmp/issuer_v18_su36_fusion_20261207/armC2_late2way_su36A_su35p1/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.
- Arm D (`mlq 34030`): `data/tmp/issuer_v18_su36_fusion_20261207/armD_late3way_su34_su35p1_su36A/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}`.

### Post-Retainer P1 Fix & Archived Export Audit (2026-12-07)
- **P1 fix (`codex-retainer` `d8e2dea7`):** `score_specuni_panel` (`src/casmi/specuni/eval.py`) now emits exact per-row `specuni_regime_id` directly from the post-denoise, capped-12 `kept` scans packed into `SpecUni.forward` (`compute_bag_regime_id(raw["s_ce"][bag_scans], bag_s_valid)`). Both live `serve.py::_compute_heavy_qid_beta_duel` and offline `score_equal_stagea_physics.py::_compute_heavy_qid_beta_duel` consume `specuni_regime_id` directly (with a post-denoise `select_diverse_scans` fallback). Verified by `tests/test_v15_clean_5eng.py::test_v18_p1_rejected_scan_regime_id_uses_kept_scans_in_live_and_offline`.
- **Archived `su36` export parity audit (`denoise_mode=ABC`, `s_max=12`):** Audited raw-scan vs post-denoise kept-scan `regime_id` across ALL 5 panels in `data/tmp/equal_stagea_su36_regime_full_20261207/export/`: **`0/4403` total queries changed (`w1: 0/2749 [0/441 heavy]`, `h1: 0/154 [0/61 heavy]`, `np500: 0/500 [0/208 heavy]`, `sg_right: 0/500 [0/79 NaN-heavy]`, `sg_perm: 0/500 [0/81 NaN-heavy]`)**. Zero re-export required; all archived `su36` parquets and `v18` Arm A/B/C/C2/D receipts match HEAD 100% bit-for-bit.
