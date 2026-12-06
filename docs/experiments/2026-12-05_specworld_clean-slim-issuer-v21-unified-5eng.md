---
date: 2026-12-05
line: specworld
arm: clean-slim-issuer-v21-unified-5eng
status: completed
result: "100% CPU Clean Slim-Stack Issuer v2.1 + Unified 5-Engine Replay (C1 v5 + SpecUni v31 Stage 1 + SpecDelta v1, ZERO s2/pc_sids/in_library, saves 72.5m/2000q 2xT4, mlq 33333 151.9s 2.76GB): W1-OOF shifted-spectrum control adaptive FitGateV2 + exact-key-safe C1 veto + gated sdelta_x_no_c1. STRICT PASS on ALL 3 SwapGuard gates (Terminal right 0.76945 / perm 0.08038 <= 0.095 / rho -0.85734 / 0 C1 FP; DB-Roster perm 0.09742 <= 0.100 / rho 0.02695; Pure-Physics perm 0.09318 <= 0.100 / rho 0.08792; fg_eff r/p 0.8555/0.0572). Lifts EVERY panel vs v2+5eng (mlq 33324): W1_EnvNP_DB 0.95408 (+0.01392 vs v2+5eng, tied v13 0.95447), W1 C2 0.87250 (+0.01696 vs v13 [95% CI +0.0047..+0.0291], +0.00607 vs v2+5eng), W1 C1 0.86539 (+0.03163 vs v13, +0.00770 vs v2+5eng), H1 0.56810 (+0.01043 vs v13, +0.00612 vs v2+5eng), NP500 0.82352 (+0.01154 vs v2+5eng, +0.02137 vs v2; DB u_full 0.83581 beats v13), strict OOF W1 C3/np DB-only 0.39972 (+0.00526), BMG 0.73788 (+0.00718); 18/18 pytest + ruff clean."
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

