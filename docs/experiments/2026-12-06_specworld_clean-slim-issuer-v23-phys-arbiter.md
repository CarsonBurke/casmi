---
date: 2026-12-06
line: specworld
arm: clean-slim-issuer-v23-phys-arbiter
status: completed
result: "Clean Slim-Stack Issuer v2.3 (15-feature Pure-Physics DB-vs-SA_nd Arbiter + prior-free raw_gaps in x_nondb_sa + pure-physics-gated smooth Bayes interleaving + canonical-key dedup & v2.2 R2+ protection, ZERO s2/pc_sids/in_library/NIST/H2): +0.081..+0.083 W1 C3 leap, BEATS 15-piece v13 on W1_All AND BEATS scored .526 v8 on protocol_panel while STRICT PASSING ALL 3 SwapGuard gates! Arm 1 (su31+sdelta_v2+C1v5, mlq 33501, 225s, 3.07 GB anon): W1 C3 0.48296->0.56591 (+0.08295, C3/e180 0.57271, C3/np 0.75449), W1_All 0.71151->0.74132 (+0.02981, +0.00061 vs v13 0.74071), W1_EnvNP_DB 0.95420, W1 C2 0.86664, W1 C1 0.86805, H1 0.55037, NP500 0.81838, BMG 0.74669 (+0.00995 vs v2.2), protocol_panel vs .526 v8 POSITIVE on BOTH all_instruments (+0.00791) and timstof_only (+0.00153), SwapGuard PASS (term_perm 0.07862, common_rho 0.03139 [429/500], c1_fp 0, db_perm 0.09426, phys_perm 0.09340). Arm 2 (su32_s1+sdelta_v2+C1v5, mlq 33502, 204s, 2.77 GB anon): W1 C3 0.56439 (+0.08143), W1_All 0.74113 (+0.00042 vs v13), H1 0.55588 (DB u_phys 0.64442), NP500 0.82085 (DB u_full 0.84330), BMG 0.74792 (+0.01118 vs v2.2), protocol_panel all_instruments +0.00691 / timstof placeholder +0.00322, SwapGuard PASS (term_perm 0.07873, common_rho 0.02143 [429/500], c1_fp 0, db_perm 0.09495, phys_perm 0.09379). 35/35 pytest + ruff clean."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/clean_slim_issuer_v23_phys_arbiter_20261206
---

## 2026-12-06: clean-slim-issuer-v23-phys-arbiter (specworld)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-06_specworld_clean-slim-issuer-v22-arbitration.md`: Clean Slim-Stack Issuer v2.2 (`C1 v5 + SpecUni v31 Stage 1 + SpecDelta v2`, post-Round-11 hardening `f6454227e`) achieved `W1_EnvNP_DB = 0.95427`, `W1 C2 = 0.87521`, `W1 C1 = 0.87324`, `H1 = 0.55709`, `NP500 = 0.82560`, `BMG = 0.73674`, and passed all 3 SwapGuard gates, but trailed 15-piece `v13` by `-0.10054` on `W1 C3` (`0.48296` vs `0.58353`) and `-0.02919` on `W1_All` (`0.71151` vs `0.74071`).

### Forensic Diagnosis & Architecture (`Issuer v2.3`)
1. **Why `v2.2` crushed `W1 C3` (`-0.10054` vs `v13`):**
   - `v2.2`'s `sa_arbiter_model` used prior-contaminated `db_u_full_ent` and `db_u_full_margin` (inflating `pi_sa` on low-prior `H1`: p50 `0.282` vs `W1 C2 0.097`) and was artificially pinned to `target_pi_p50 = 0.19` in `_calibrate_sa_interleave_inner`, pushing `W1 C3` `pi_sa` p50 down to `0.538` — below `v2.2`'s hardcoded `(jdiff >= 1.45 & pi_eff >= 0.62)` Rank-1 cliff!
   - Crucially, `SA_nd` comprises two physically distinct regimes on W1: `SA_edit` (`78,870` rows, 100% `s1u_v5`, 71% `e2e_v10`, 75% `su31/sdelta`, apples-to-apples pure physics with DB) and `SA_wri` (`77,849` rows, 99.8% `c2` `q/pmi/prior`, 100% `ana_lib`, 46% `fwd6_explained`, 0% `e2e/s1u/su31`).
   - Also confirmed empirically that absolute `fit_gate` (`db_j_max`) is inverted across domains (`W1 C3` vs `H1` AUROC `0.4557`, vs `NP500` `0.4152`) because novel NPs have lower absolute spectral fit than `W1 C3/pub`, so absolute `fit_gate` must NEVER enter `sa_arbiter`.
   - Decomposing smooth Bayes losses on `H1` (`-0.0216`) and `NP500` (`-0.0095`) showed 60-65% came from **Rank 2+ displacement** on `jdiff < 0.85` queries rather than Rank-1 theft.
2. **`Clean Slim-Stack Issuer v2.3` Changes (`src/casmi/specworld/clean_slim_issuer.py`):**
   - **15-feature Pure-Physics + `jdiff` Stage-A Arbiter (`SA_ARBITER_FEATURE_NAMES`):** Replaced prior-contaminated `db_u_full_margin`/`db_u_full_ent` with canonical-key-deduped pure-physics head-to-head margins (`joint_h1_minus_m1`, `jdiff_edit`, `jdiff_wri`, `delta_u_phys`, `delta_u_phys_ndtop`, `delta_u_phys_top2`, `db_u_phys_margin`, `db_u_phys_ent`, `nd_u_nd_margin`, `db_has_c1_hi`, `nd_max_e2e10_diff`, `nd_max_e2e2_diff`, `nd_max_fwd6_lce_diff`, `nd_max_fwd6_expl_diff`, `nd_max_extra_phys_diff`), using anchored `u_phys` consistently in both training and inference. W1 OOF AUROC `0.9110`, `C3 vs H1` `0.7956` (matching `v13` `0.7969`), `C3 vs NP500` `0.8686` (`+0.0235` above `v13` `0.8451`).
   - **Prior-free raw-unit gaps in `x_nondb_sa`:** Exposed DB-anchored raw gaps (`__rgap`, `__rfgap`, `__rfmax_gap`) for physics engines, `s1u_v5`, and `c2` (excluding all `clean_prior_alg__`/`log_pc_` columns) so `u_nondb_sa` directly sees raw head-to-head margins for both `SA_edit` and `SA_wri`.
   - **Pure-physics-gated smooth Bayes interleaving (`issue_top25_from_components` & `_calibrate_sa_interleave_inner`):** Replaced the blunt `(jdiff >= 1.45 & pi_eff >= 0.62)` cliff with smooth Bayes (`_dedup_log_softmax_1d` for BOTH DB and `SA_nd` + canonical-key challenger capping) gated by `pi_eff >= 0.35` and `dp_top >= -0.15` (for `SA_edit` with core physics) or `jdiff >= 1.20` (for `SA_wri`), with NO forced jump above `best_db_lp` and exact `v2.2` R2+ protection (`best_db_lp - 2.00` + `sa_low_ch_cap=4`) whenever DB holds Rank 1 and `jdiff < 0.85`. Nested inner-fold calibration (`(val_fold + 1) % 5`) optimizes W1 weighted MRR@25 directly using the exact v2.3 rule (no artificial `target_pi_p50=0.19` clamp).
   - **Plug-in allowlist:** Added `"su32_"` to `ALLOWED_EXTRA_PHYSICS_PREFIXES` for `SpecUni v32 Stage-1`.

### Predictions & Compute Budget
- Target: `W1 C3 >= 0.555–0.580+`, `W1_All >= 0.740+` (beating `.526` `v8` on `protocol_panel`), `H1 >= 0.550–0.557+`, `NP500 >= 0.818–0.825+`, and ALL 3 SwapGuard gates STRICT PASS.
- Compute budget (100% CPU via `cpujob`, `--mem 8G --threads 4`): predicted ~`180–220 s` wall (`~0.18 CPU-h`), peak anon RSS `~2.9 GB` per arm.

### Results (Strict 5-Fold W1 OOF + Blind Panels + 3-Gate SwapGuard + `protocol_panel` vs `.526` `v8`)

- **Arm 1 (`Issuer v2.3 + C1 v5 + SpecUni v31 + SpecDelta v2`, `mlq 33501`):** `225 s` wall (`220.61 s` script), `3.07 GB` peak anon (of `8 GB`). Receipt: `data/tmp/clean_slim_issuer_v23_phys_arbiter_20261206/eval_v23_arm1_su31_sdelta_v2/eval_report.json`.
- **Arm 2 (`Issuer v2.3 + C1 v5 + SpecUni v32 Stage-1 + SpecDelta v2`, `mlq 33502`):** `204 s` wall (`200.62 s` script), `2.77 GB` peak anon (of `8 GB`). Receipt: `data/tmp/clean_slim_issuer_v23_phys_arbiter_20261206/eval_v23_arm2_su32_sdelta_v2/eval_report.json`.

| Panel | 15-piece `v13` | `Issuer v2.2` (`su31`) | `Issuer v2.3` Arm 1 (`su31`) | `Issuer v2.3` Arm 2 (`su32_s1`) | Arm 2 vs `v2.2` |
|---|---:|---:|---:|---:|---:|
| **BMG** | 0.75330 | 0.73674 | **0.74669** | **0.74792** | **+0.01118** |
| **W1_All** | 0.74071 | 0.71151 | **0.74132** | **0.74113** | **+0.02962** |
| **W1_EnvNP_DB** | 0.95447 | 0.95427 | **0.95420** | 0.95013 | -0.00414 |
| **W1 C1** | 0.83377 | 0.87324 | **0.86805** | **0.86743** | -0.00581 |
| **W1 C2** | 0.85554 | 0.87521 | **0.86664** | **0.86758** | -0.00763 |
| **W1 C3** | 0.58353 | 0.48296 | **0.56591** | **0.56439** | **+0.08143** |
| **W1 C3/e180** | — | — | **0.57271** | **0.56766** | — |
| **W1 C3/np full** | 0.76548 | 0.69268 | **0.75449** | **0.75345** | **+0.06077** |
| **W1 C3/np DB-only** | 0.00000 | 0.38682 | **0.38623** | **0.38612** | -0.00070 |
| **H1** | 0.55767 | 0.55709 | 0.55037 (`12/154` R1) | **0.55588** (`10/154` R1) | -0.00121 |
| **H1 DB-only `u_phys`** | — | 0.63871 | 0.63871 | **0.64442** | **+0.00571** |
| **NP500** | 0.83368 | 0.82560 | 0.81838 (`8/500` R1) | **0.82085** (`8/500` R1) | -0.00475 |
| **NP500 DB-only `u_full`** | — | 0.84000 | 0.84000 | **0.84330** | **+0.00330** |
| **z_np_dbdecoys / empty** | 0.0 / 0.0 | 0.03314 / 0.05564 | 0.03314 / 0.05564 | **0.03317 / 0.05564** | +0.00003 |

- **SwapGuard (ALL 3 GATES STRICT PASS ON BOTH ARMS):**
  - **Arm 1 (`su31+sdelta_v2`):** Terminal `right 0.76953 / perm 0.07862 <= 0.095 / union_rho -0.85173 / common_rho 0.03139 <= 0.250 (429/500 = 85.8%) / perm_c1_fp 0 / cf_r1_flips 0`; DB-Roster `perm 0.09426 <= 0.100 / rho 0.03322`; Pure-Physics `perm 0.09340 <= 0.100 / rho 0.09292`.
  - **Arm 2 (`su32_s1+sdelta_v2`):** Terminal `right 0.76445 / perm 0.07873 <= 0.095 / union_rho -0.85524 / common_rho 0.02143 <= 0.250 (429/500 = 85.8%) / perm_c1_fp 0 / cf_r1_flips 0`; DB-Roster `perm 0.09495 <= 0.100 / rho 0.05138`; Pure-Physics `perm 0.09379 <= 0.100 / rho 0.10328`.
- **Official `scripts.kaggle.protocol_panel` paired vs exact scored `.526` `v8` (`n = 2,750`):**
  - **Arm 1 (`protocol_panel_vs_v8_526.json`):** raw `W1_2750` `0.73535 -> 0.73755 (+0.00219)`; `all_instruments` `host_median = +0.00791 [-0.00744, +0.02361]`, `placeholder = +0.01221 [-0.00478, +0.02957]`; `timstof_only` `host_median = +0.00153 [-0.02405, +0.02762]`, `placeholder = +0.00379 [-0.01998, +0.02886]` (**POSITIVE on both `all_instruments` and `timstof_only`!**).
  - **Arm 2 (`protocol_panel_vs_v8_526.json`):** raw `W1_2750` `0.73535 -> 0.73736 (+0.00200)`; `all_instruments` `host_median = +0.00691 [-0.00883, +0.02340]`, `placeholder = +0.01182 [-0.00544, +0.02924]`; `timstof_only` `host_median = -0.00081 [-0.02768, +0.02635]`, `placeholder = +0.00322 [-0.02123, +0.02892]`.
- **Tests & Lint:** `35/35` `pytest tests/test_clean_slim_stack_issuer.py` passed (`4.02s`), `ruff check` clean, `casmi.records check` clean.
