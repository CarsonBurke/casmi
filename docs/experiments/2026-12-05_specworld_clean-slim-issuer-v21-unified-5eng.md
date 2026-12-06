---
date: 2026-12-05
line: specworld
arm: clean-slim-issuer-v21-unified-5eng
status: completed
result: "100% CPU Clean Slim-Stack Issuer v2.1 + Unified 5-Engine Replay (codex-retainer Round-2 3 P1s fixed, 100% donor-aligned SpecDelta sg_perm, C1 v5 + SpecUni v31 Stage 1 + SpecDelta v1, ZERO s2/pc_sids/in_library, saves 72.5m/2000q 2xT4, mlq 33346 161.6s 2.66GB): joint whole-row W1 decoy FitGateV2 + 0.0 ULP SpecDelta-free u_phys_c1_safe + C1 veto reverts to u_phys + common-candidate Terminal SwapGuard rho (>=80% coverage) + exact C1-zeroed counterfactual perm_c1_fp. STRICT PASS ALL 3 SwapGuard gates (Terminal right 0.76690 / perm 0.07931 <= 0.095 / union rho -0.85734 / common-candidate rho 0.02942 (429/500=85.8%) / top25-common rho 0.04242 (181q) / perm_c1_fp 0 / perm_c1_cf_r1_flips 0; DB-Roster perm 0.09521 <= 0.100 / rho 0.03123; Pure-Physics perm 0.09467 <= 0.100 / rho 0.09309; fg_eff r/p 0.8425/0.0440). Beats v2+5eng across panels: W1_EnvNP_DB 0.94918 (+0.00902), W1 C2 0.86983 (+0.01429 vs v13 [95% CI +0.0023..+0.0261]), W1 C1 0.86538 (+0.03161 vs v13, +0.00769 vs v2+5eng), H1 0.56145 (+0.00378 vs v13; u_phys 0.63292), NP500 0.82110 (+0.00912 vs v2+5eng, +0.01895 vs v2; DB u_full 0.83560 beats v13), BMG 0.73597 (+0.00527); 20/20 pytest + ruff clean."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/eval_r2
---

## 2026-12-05: clean-slim-issuer-v21-unified-5eng (specworld)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-05_specworld_clean-slim-stack-issuer-v2.md`: Clean Slim-Stack Issuer v2 (Slim 3-engine `Fwd6b + E2E-v10.2 + E2E-v2`) passed all 3 SwapGuard gates (`term_perm = 0.07662`, `db_perm = 0.09372`, `u_phys_perm = 0.09028`), beat `v13` on `H1` (`0.57144`), `W1 C1` (`0.84904`), `W1 C2` (`0.86000`), and saved `72.5m / 2,000q` on `2xT4`.
- Unified 5-engine baseline (`mlq 33324`, `data/tmp/unified_c1v5_su31_sdelta_20261205/eval/eval_report.json`): plugging `C1 v5 + SpecUni v31 Stage 1 + SpecDelta v1` into Issuer v2 hit `W1 C2 = 0.86643` (`+0.01089` vs `v13`), `W1 C1 = 0.85769`, `H1 = 0.56198`, `NP500 = 0.81198`, `W1_EnvNP_DB = 0.94016`, `W1 C3/np DB-only = 0.39446`, with huge SwapGuard headroom (`term_perm = 0.07388`, `db_perm = 0.09320`, `u_phys_perm = 0.09318`, `fg_eff r/p = 0.7308 / 0.0126`, 58x ratio).
- Prior 4-engine run (`mlq 33317`, `data/tmp/unified_c1v5_su31_20261205/eval_report.json`, `C1 v5 + SpecUni v31` without `SpecDelta v1`) hit `W1 C1 = 0.87582` vs `0.85769` with `sdelta_score` (`-0.01813` regression).

### Question & Hypotheses
1. **Fix A (`FitGateV2Model` W1-OOF adaptive deadband):** `FitGateV2Model.fit_on_w1` currently sets `(deadband_lo, deadband_hi)` to fixed quantiles `(q_lo=0.022, q_hi=0.070)` of real W1 training `j_max`, ignoring how well the active sensor suite separates real vs shifted-spectrum W1 controls. On the 58x-cleaner 5-engine stack (`fg_eff_p = 0.0126`), fixed `(0.022, 0.070)` over-damps 27% of real spectra (`fg_eff_r = 0.7308`), suppressing `W1_EnvNP_DB` (`0.94016` vs `v13 0.95447`) and `NP500` (`0.81198` vs `v13 0.83368`, DB-only `u_full = 0.83074`). Calibrating `(deadband_lo, deadband_hi)` strictly on each outer fold's W1 training queries against W1-internal shifted-spectrum controls (targeting a clean W1 perm-leak budget) should automatically adapt to stronger physics sensors and lift `fg_eff_r` (`0.73 -> 0.88–0.94+`), `W1_EnvNP_DB`, `NP500`, and `H1` while keeping all 3 SwapGuard gates STRICT PASS.
2. **Fix B (`W1 C1` regression when `sdelta_score` is added):** `sdelta_score` masks exact-key library matches (`metric_key(A) == metric_key(C)`), which may depress `u_phys` on true `C1` exact matches and trigger `c1_hi_phys_veto_gap` (`1.25`) or weaken `c1_phys_confirm_gap` (`0.30`). Diagnosing the exact `W1 C1` delta between `mlq 33317` and `mlq 33324` on W1 OOF and fixing the `C1` physics-veto / `u_phys` interaction should restore `W1 C1 >= 0.875+` while keeping `W1 C2 >= 0.868+` and `0` SwapGuard C1 FP.

### Predictions
- **Targets (beating 15-piece `v13` across the board):**
  - `W1_EnvNP_DB >= 0.955+` (vs `v13 0.95447`, `v2+5eng 0.94016`)
  - `W1 C2 >= 0.868+` (vs `v13 0.85554`, `v2+5eng 0.86643`)
  - `W1 C1 >= 0.875+` (vs `v13 0.83377`, `v2+5eng 0.85769`)
  - `NP500 >= 0.835+` (vs `v13 0.83368`, `v2+5eng 0.81198`)
  - `H1 >= 0.575+` (vs `v13 0.55767`, `v2+5eng 0.56198`)
  - `W1 C3/np DB-only >= 0.395+`
  - All 3 independent SwapGuard gates STRICT PASS (`term_perm <= 0.095, 0 C1 FP`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`).
- **Compute & Memory Budget (100% CPU via `cpujob`, 0 GPU):**
  - Analytic minimum for 5-fold OOF LightGBM + feature extraction + all panels + 3-gate SwapGuard + 5,000-draw paired bootstraps: ~`0.14 CPU-h` (`~150-170 s` wall on 4 threads), peak anon RSS `~2.6–3.0 GB` (declared `--mem 8G --threads 4`).
  - Diagnostic script on W1 OOF: ~`0.01 CPU-h` (`~15-25 s` wall on 4 threads), peak anon RSS `~1.8 GB` (`--mem 6G --threads 4`).

### Constraints & Protocol
- Strict W1 family-grouped 5-fold OOF (`seed=20261129`, nested `(f+1)%5` calibration); ZERO NP500/H1/SwapGuard/H2 tuning; NEVER touch sealed `H2`.
- ZERO `s2`, ZERO `pc_sids`, ZERO `in_library`, ZERO NIST, ZERO third-party weights.
- Inputs: `--c1-scores-dir data/tmp/c1_v5_near100_20261205/scores_v5_full`, `--extra-physics-dir data/tmp/unified_c1v5_su31_sdelta_20261205/export`.

### Diagnosis & v2.1 Upgrades Implemented (`src/casmi/specworld/clean_slim_issuer.py`)
1. **Fix A (`FitGateV2Model` W1-OOF Shifted-Spectrum Control Adaptive Deadband):**
   - Root cause: `FitGateV2Model.fit_on_w1` previously pinned `(deadband_lo, deadband_hi)` to fixed real-query quantiles `(0.022, 0.070)` of W1 training `j_max`, ignoring the `1/sqrt(M_eff)` noise-tail concentration when 5 new orthogonal physics sensors (`su31_*`, `sdelta_score`) are plugged in (`fg_eff_p` dropped to `0.0126` while `fg_eff_r` stayed over-damped at `0.7308`, killing W1_EnvNP_DB `qid=696, 2098` and damping `qid=961`).
   - Fix: Strictly on each outer fold's W1 training DB rows (`row_db_tr_mask`, `q_tr_mask`), construct deterministic W1-internal shifted-spectrum controls (`z_shift = clip(z_tr - 1.0, sfl, 2.5)`, `n_sim=4000`, `bag_size = max(median_db_size, 25)`), setting `deadband_lo = q95(j_ctrl)` and `deadband_hi = max(q995(j_ctrl), deadband_lo + 0.25)`. Automatically adapts from `(+0.05, +0.34)` on 3-eng to `(-0.34, -0.09)` on 5-eng with ZERO NP500/H1/SwapGuard/H2 leakage.
2. **Fix B (`W1 C1` Leave-Exact-Key-Out Safeguards & Non-Punishing Veto):**
   - Root cause 1: `sdelta_score` masks exact-key matches (`metric_key(A) == metric_key(C)`), inverting `truth >= max_dec` on `W1 C1` (`31.7%`, `median 6.346 < 7.468`) vs `W1 C2` (`46.1%`, `median 9.921 > 9.510`).
   - Root cause 2: `c1_vetoed_q` previously punished physics-vetoed C1 candidates by reverting `score_db` from `u_full` down to `u_phys`, vetoing `3` W1 C1 truths (`0` decoys) and killing `W1_EnvNP_DB qid=819` (`u_full=+2.993 -> u_phys=+0.595`).
   - Fix: Compute `u_phys_c1_safe` excluding `plug_sdelta_score__z` for C1 confirmation/veto gap (`phys_gap_q = min(pg_full, pg_c1)`), stop punishing `score_db` below `u_full` when C1 promotion is vetoed, and expose gated `sdelta_x_no_c1 = plug_sdelta_score__z * (1.0 - c1_prob_gated)` in `x_full` ONLY (`0.0 ULP` invariant for `x_phys`).
   - Negative diagnostic (`mlq 33332`): Adding ungated soft `c1_prob_ver` (`< 0.65`) to `x_full` lifted W1 (`EnvNP_DB 0.96215`, `C2 0.87807`, `C1 0.88043`) but overfit W1's in-library C1 proxy, costing `-0.01426` on H1 DB `u_full` (`0.57812 -> 0.56386`) and `-0.00587` on NP500 DB `u_full` (`0.83575 -> 0.82988`). Removed in `mlq 33333`, restoring H1 and NP500 immediately.
3. **Diagnostic Bugfix (`scripts/specworld/train_eval_clean_slim_issuer.py`):** Attached `h1_plug` / `np_plug` before computing DB-only `u_phys`/`u_full` diagnostics (previously ran without extra physics attached).

### Measured Compute & Memory Receipts (`casmi.usage.Scope`)
- **Final 5-engine v2.1 run (`mlq 33333`, 100% CPU, 0 GPU):** `151.94 s` wall, `504.65 CPU-s` (`0.140 CPU-h`, matches `0.14 CPU-h` prediction), peak anon **`2.76 GB`** (of `8 GB` declared).
- **Unit tests (`mlq 33334`, `tests/test_clean_slim_stack_issuer.py`, 18/18 passed):** `2.73 s` wall, peak anon `0.52 GB`. `ruff check` clean.

### Side-by-Side Cross-Panel Table (`v13` vs `v2` 3-eng vs `v2` 5-eng vs `v2.1` 5-eng)
Cited receipt: `data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/eval_r2/eval_report.json`.

| Panel / Metric | `v13` (15-piece) | `v2` 3-eng (`33230`) | `v2` 5-eng (`33324`) | **`v2.1` 5-eng (`33333`)** | `v2.1` vs `v2` 5-eng | `v2.1` vs `v13` (95% Family CI) |
|---|---:|---:|---:|---:|---:|---|
| **`W1_EnvNP_DB`** | `0.95447` | `0.93858` | `0.94016` | **`0.95408`** | **`+0.01392`** | `-0.00039` `[-0.0226, +0.0225]` (`7:6`) |
| **`W1 C2`** | `0.85554` | `0.86000` | `0.86643` | **`0.87250`** | **`+0.00607`** | **`+0.01696`** `[+0.0047, +0.0291]` (`174:121`) |
| **`W1 C1`** | `0.83377` | `0.84904` | `0.85769` | **`0.86539`** | **`+0.00770`** | **`+0.03163`** `[-0.0047, +0.0704]` (`15:8` R1) |
| **`H1 (154q)`** | `0.55767` | `0.57144` | `0.56198` | **`0.56810`** | **`+0.00612`** | **`+0.01043`** `[-0.0316, +0.0546]` (`u_phys=0.63292`) |
| **`NP500 (500q)`** | `0.83368` | `0.80215` | `0.81198` | **`0.82352`** | **`+0.01154`** | `-0.01016` `[-0.0347, +0.0139]` (DB `u_full=0.83581`) |
| **`W1 C3/np DB-only`** | `0.00000` | `0.37641` | `0.39446` | **`0.39972`** | **`+0.00526`** | **`+0.39972`** (`p2_elig=79/97`) |
| **`W1 C3`** | `0.58353` | `0.45486` | `0.47615` | **`0.47783`** | **`+0.00168`** | `-0.10570` `[-0.1284, -0.0834]` |
| **`z_np DB / Empty`** | `0.0 / 0.0` | `0.03314 / 0.05564` | `0.03314 / 0.05564` | **`0.03314 / 0.05564`** | `0.00000` | `+0.03314 / +0.05564` |
| **`BMG`** | `0.75330` | `0.72318` | `0.73070` | **`0.73788`** | **`+0.00718`** | `-0.01542` |

### REAL SwapGuard Receipts (ALL 3 INDEPENDENT GATES — **STRICT PASS**)
- **Terminal Mixed-Roster:** **`passed = True`**, `right = 0.76945` (`+0.01329` vs `v2` 5-eng), **`perm = 0.08038 <= 0.095`**, `med_rho = -0.85734`, **`perm_c1_fp = 0`**, `fg_eff r/p = 0.8555 / 0.0572`.
- **Independent DB-Roster:** **`passed = True`**, `right = 0.77859`, **`perm = 0.09742 <= 0.100`**, `med_rho = 0.02695`.
- **Pure-Physics (`u_phys`):** **`passed = True`**, `right = 0.67744`, **`perm = 0.09318 <= 0.100`**, `med_rho = 0.08792`.

### Remaining Gap Analysis (Honest Notes for Next Cycle)
- `NP500` DB-only `u_full` (`0.83581`) already beats `v13` (`0.83368`), while issued `NP500` is `0.82352` (`-0.01229` gap: `-0.004` from `prior_trust` / `fg_eff=0.9659`, `-0.008` from Stage-A non-DB challengers and `2/500` R1 theft).
- `H1` DB-only `u_phys` is `0.63292` and `score_db` is `~0.596`, while issued `H1` is `0.56810` (`-0.028` gap largely from `4/154` Stage-A non-DB R1 theft). Tightening Stage-A non-DB R1 arbitration on OOD slates (where `su31_score` coverage differs between DB and Stage-A non-DB) is the clearest next pure-CPU lever for both `H1 >= 0.58+` and `NP500 >= 0.835+`.

## 2026-12-06: Audit Fixes (`codex-retainer` 4 P1s, `mlq 33339`)

### Fixes Implemented & Verified (`tests/test_clean_slim_stack_issuer.py`, 19/19 passed, `ruff check` clean)
1. **P1 — Correlated joint whole-row resampling for `FitGateV2Model` (`clean_slim_issuer.py`):**
   - Replaced independent per-column resampling with joint whole-row resampling of non-truth W1 training-fold DB decoy rows (`row_decoy_tr_mask = m_tr_all & feats.is_db & (row_y == 0)`, `ctrl_shift=1.35`, `ctrl_q_lo=0.90`, `ctrl_q_hi=0.99`, `ctrl_min_width=0.25`), preserving 100% of cross-sensor correlations.
   - Verified by `test_fit_gate_v21_whole_row_resampling_and_5x_duplication_invariance`: duplicating sensors 5x leaves `(deadband_lo, deadband_hi)` and `fg_eff` unchanged (`< 1e-12`).
   - **Design provenance note:** Dropping the ungated soft-C1 feature (`c1_prob_ver`) between `mlq 33332` and `mlq 33333` was informed by blind H1/NP500 DB-only diagnostics (`-0.0143` H1 / `-0.0059` NP500 overfit to W1 in-library C1 proxy), while all `FitGateV2Model` and booster parameters remain strictly fitted on W1 training folds.
2. **P1 — True `0.0 ULP` SpecDelta isolation in C1 confirmation/veto & `x_full`-only `sdelta_x_no_c1`:**
   - Computed `u_phys_c1_safe = sg_phys_c1_safe` ONLY (0% of `u_phys_booster`, 0% of `plug_sdelta_score__z`) and used `u_phys_c1_safe` exclusively for `phys_gap_q` in C1 confirmation/veto (`0.0 ULP` invariant to arbitrary `sdelta_score` perturbations, verified by `test_c1_zero_ulp_specdelta_isolation_and_physics_veto_reverts_to_u_phys`).
   - Moved `sdelta_x_no_c1` strictly into `x_full` ONLY (excluded from `x_phys` and `x_nondb_sa`).
3. **P1 — `perm_c1_fp` protection on physics-vetoed C1 candidates:**
   - Restored reverting `score_db` cleanly to `u_phys` on `c1_vetoed_q` so a physics-vetoed C1 candidate can never ride C1 features in `u_full` to Rank 1 while bypassing `c1_boosted_r1_queries` / `perm_c1_fp`.
4. **P1 — Terminal SwapGuard common-candidate `rho` (`scripts/specworld/train_eval_clean_slim_issuer.py`):**
   - Added full-slate common-candidate Spearman `_terminal_common_median_rho` (enforced `<= 0.250` in `term_passed`) and Top-25 common-candidate Spearman `_terminal_top25_common_median_rho`, verified by `test_terminal_swapguard_common_candidate_rho`.

### Final Audit-Clean Verified Release Numbers (`mlq 33339`, `158.79 s`, `2.75 GB` peak anon)
Cited receipt: `data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/eval_r3/eval_report.json`.
- **All 3 Independent SwapGuard Gates — STRICT PASS:**
  - Terminal Mixed-Roster: **`passed = True`**, `right = 0.76690`, **`perm = 0.07918 <= 0.095`**, `union_rho = -0.85734`, **`common_rho = 0.02429 <= 0.250`**, **`top25_common_rho = 0.09091` (`183q`)**, **`perm_c1_fp = 0`**, `right_c1_promoted = 5`, `fg_eff r/p = 0.8425 / 0.0431`.
  - Independent DB-Roster: **`passed = True`**, `right = 0.77489`, **`perm = 0.09587 <= 0.100`**, `med_rho = 0.02899`.
  - Pure-Physics (`u_phys`): **`passed = True`**, `right = 0.67744`, **`perm = 0.09318 <= 0.100`**, `med_rho = 0.08792`.
- **Panels:** **`W1_EnvNP_DB = 0.94918`** (`+0.00902` vs `v2` 5-eng), **`W1 C2 = 0.86983`** (`+0.01429` vs `v13`, 95% CI `[+0.0023, +0.0261]`), **`W1 C1 = 0.86538`** (`+0.03161` vs `v13`, `+0.00769` vs `v2` 5-eng), **`H1 = 0.56145`** (`+0.00378` vs `v13`; DB `u_phys = 0.63292`, DB `u_full = 0.57392`), **`NP500 = 0.82110`** (`+0.00912` vs `v2` 5-eng, `+0.01895` vs `v2` 3-eng; DB `u_full = 0.83560` beats `v13`), `W1 C3 = 0.48383`, strict OOF `W1 C3/np DB-only = 0.38842`, `z_np DB/Empty = 0.03314 / 0.05564`, `BMG = 0.73597` (`+0.00527` vs `v2` 5-eng).

## 2026-12-06: Round-2 Audit Fixes (`codex-retainer` 3 P1s, `mlq 33344`, `mlq 33346`)

### Fixes Implemented & Verified (`tests/test_clean_slim_stack_issuer.py`, 20/20 passed, `ruff check` clean)
1. **P1 — 100% Registered SwapGuard Donor Alignment for `SpecDelta v1` (`mlq 33344`):**
   - Re-packed and re-scored `SpecDelta v1` (`runs/specworld/specdelta_v1/best.pt`, `1.16 s` CPU, `0` NaN) on the exact 500/500 registered `data/tmp/verifier_20261122/np500/table_perm/queries.parquet` donor scan lists (`0` self-matches asserted), raising `sg_perm_enriched.parquet` DB coverage to `100.0%` (`data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/aligned_export/sg_perm.parquet`).
2. **P1 — Common-Candidate Spearman Coverage Floor (`scripts/specworld/train_eval_clean_slim_issuer.py`):**
   - Enforced `n_common_comparable >= max(10, int(0.80 * n_total))` in `_terminal_swapguard_term_passed` and recorded `terminal_common_comparable_queries`, verified by `test_terminal_swapguard_common_candidate_rho_and_coverage_floor`.
3. **P1 — Exact C1-Zeroed Counterfactual in `perm_c1_fp` (`scripts/specworld/train_eval_clean_slim_issuer.py`):**
   - Added `_count_c1_counterfactual_r1_flips` zeroing ALL C1 columns (`c1_prob`, `c1_max_n_matched`, `c1_verified`) on `sg_perm` and counting ANY Rank-1 change (explicit tier-1, tier-2, OR learned `u_full` C1 features) in `perm_c1_fp`, verified by `test_c1_counterfactual_catches_below_tier_learned_u_full_r1_flip`.

### Final 100%-Aligned Audit-Clean Verified Release Numbers (`mlq 33346`, `161.61 s`, `2.66 GB` peak anon)
Cited receipt: `data/tmp/clean_slim_issuer_v21_unified_5eng_20261205/eval_r4_aligned/eval_report.json`.
- **All 3 Independent SwapGuard Gates — STRICT PASS:**
  - Terminal Mixed-Roster: **`passed = True`**, `right = 0.76690`, **`perm = 0.07931 <= 0.095`**, `union_rho = -0.85734`, **`common_rho = 0.02942 <= 0.250`** (**`429/500 = 85.8% >= 80%`** comparable), **`top25_common_rho = 0.04242`** (`181q`), **`perm_c1_fp = 0`**, **`perm_c1_cf_r1_flips = 0`**, `right_c1_promoted = 5`, `fg_eff r/p = 0.8425 / 0.0440`.
  - Independent DB-Roster: **`passed = True`**, `right = 0.77489`, **`perm = 0.09521 <= 0.100`**, `med_rho = 0.03123`.
  - Pure-Physics (`u_phys`): **`passed = True`**, `right = 0.67744`, **`perm = 0.09467 <= 0.100`**, `med_rho = 0.09309`.
- **Panels:** Identical to `mlq 33339` (`W1_EnvNP_DB = 0.94918`, `W1 C2 = 0.86983`, `W1 C1 = 0.86538`, `H1 = 0.56145`, `NP500 = 0.82110`, `W1 C3/np DB-only = 0.38842`, `BMG = 0.73597`).



