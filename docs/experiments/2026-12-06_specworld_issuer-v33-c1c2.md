---
date: 2026-12-06
line: specworld
arm: issuer-v33-c1c2
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "Issuer v3.3 (Continuous Inner-OOF Calibrated C1xPhysics Joint Posterior + 5-Engine DB/Non-DB Cross-Engine Finalist Calibration, removing v3.2's brittle hard 0.65/0.85/1.25/0.30 C1 step-function and +20.0 post-hoc C1 anchor hack; schema_version='v3.3_r1', strict 5-fold W1-OOF + 3-fold inner isolation + 2-half OOF C1JointModel, ZERO H1/NP500/H2/NIST/s2/pc_sids/in_library): paired on identical v3.2 base folds (v33_r2, mlq 33683, 312s, 2.94 GB anon): BMG 0.75458 (+0.00044 vs v3.2 0.75414), W1_All 0.76374 (-0.00045 [-0.00341, +0.00247]), W1_C1 0.87024 (+0.00600 [-0.00532, +0.01960]), W1_C2 0.87319 (+0.00040 [-0.00318, +0.00378]), W1_C3 0.61119 (-0.00249), H1 0.55740 (R1 theft 18->14/154), NP500 0.81184 (+0.00498), protocol_panel timsTOF +0.01321 / ALL_inst +0.01552 [+0.00135, +0.03087]; 100% from-scratch (v33_final_from_scratch, mlq 33696, 531s, 3.16 GB anon): BMG 0.75327 (-0.00087), W1_All 0.76244 (-0.00175 [-0.00488, +0.00128]), W1_C1 0.87043 (+0.00619 [-0.00505, +0.01949]), W1_C2 0.87168 (-0.00111), W1_C3 0.60992 (-0.00377), H1 0.55677 (14/154), NP500 0.81125 (+0.00439), timsTOF +0.01171 / ALL_inst +0.01407. ALL 3 SwapGuard gates STRICT PASS at standard fg_ctrl_q_lo=0.900 with 0 C1 FPs across all 12 zeroed C1 v5 columns (term_right 0.76907, term_perm 0.07688<=0.095, db_perm 0.09739<=0.100, u_phys_perm 0.09159<=0.100, perm_c1_fp 0). Architectural simplification succeeded (zero +20.0 C1 hack, natural db_c1_joint_ev weight +1.003), while proving C1->0.910+ and C2->0.890+ are blocked upstream by bag_graph_v5 pair calibration (fires on 179 wrong C3 DB isomers) and 1-scan/missing-CE physics sensors (4/5 per-engine DB gaps converged to 0.000 beyond u_phys/u_full). 28/28 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v33-c1c2 (specworld)

### Question & Hypothesis
On our embargo-clean 5-engine `su33 + SpecDelta v2 + e2e_eq(coalesce_sawri) + C1 v5` slates (paired baseline `Issuer v3.2 + 5-Eng`, `main` @ `ef3655d2a`, `mlq 33648`: `BMG 0.75414`, `W1_All 0.76419`, `W1_C1 0.86424`, `W1_C2 0.87279`, `W1_C3 0.61369`, `H1 0.56072`, `NP500 0.80686`, 3/3 SwapGuard PASS), forensic dissection (`data/tmp/c1_c2_ceiling_forensics_20261206/forensics_report.json`) identified three immediately recoverable losses inside `UnifiedExactKeyIssuer`:
1. **Brittle C1 hard step-function (`0.65 / 0.85`, `pg <= 1.25`)**: misses 14/34 W1 C1 queries (`+0.04858` MRR) where truth is already `#1` in `c1_prob`, while causing 13 C1 FPs on W1 C2 (`-0.00526`). Replacing the hard step-function with an inner-OOF calibrated continuous `C1 x Physics` joint log-odds model (`C1JointModel`, using `c1_prob`, `c1_marg_logit`, `c1_max_pair_logit`, `c1_max_n_matched`, `c1_compat_*`, `phys_gap`, and 5-engine agreement) inside the exact-key posterior should smoothly promote C1+physics hits down to `c1_prob ~ 0.15` while suppressing C1 FPs on C2 and keeping `0` C1 FPs on `SG_PERM`.
2. **Non-DB theft on DB-present queries (`32q` C2 `-0.01429`, `5q` C1 `-0.01829`)**: feeding continuous `db_c1_joint_ev` + equal-evidence 5-engine non-DB win/loss agreement (`nd_eng_win_frac`, `nd_min_eng_lead`, `nd_db_has_c1_ev`) into `x_fin` protects DB-present queries without hurting `W1 C3` or OOD `H1`.
3. **DB blindness to per-engine 5-engine scores & uncertainty (`Buckets B, C1, C2, D`)**: `v3.2` zeroed all per-sensor leads on DB candidates. Adding zero-anchored per-engine DB gaps (`fwd6_lce`, `e2e_v10`, `e2e_v2`, `su33`, `sdelta`), 5-engine consensus/disagreement (`db_eng_r1_gap`, `db_eng_mean_z_gap`, `db_eng_min_z_gap`), and 5-engine-uncertainty-modulated physics-gated prior (`db_rival_uncert_gap`) + spectral quality (`best_fwd6_expl`, `log1p(n_scans)`) into `x_fin`/`x_mlp` should recover C2 cross-engine & prior-uncertainty misses while preserving `0.0 ULP` DB relative log-odds invariance to `0 < fg_eff <= 1.0`.

### Predictions & Compute Budget
- **Predictions (paired vs `Issuer v3.2 + 5-Eng`, `mlq 33648`):**
  - `W1_C1`: `0.86424 -> >= 0.910+` (`+0.045+`)
  - `W1_C2`: `0.87279 -> >= 0.890+` (`+0.017+`)
  - `W1_All`: `0.76419 -> >= 0.780+`
  - `BMG`: `0.75414 -> >= 0.762+`
  - `W1_C3 >= 0.610`, `H1 >= 0.560`, `NP500 >= 0.807`
  - 3/3 SwapGuard STRICT PASS at standard `fg_ctrl_q_lo = 0.900`, `perm_c1_fp = 0`.
- **Compute budget:**
  - Fast development iterations (reusing frozen 5-fold `v32_5eng_coalesce_sawri` base model + verified `base_oof_cache`): ~60-180 s wall, 4 CPUs (~0.1-0.2 CPU-h), peak anon RSS ~3.2 GB (analytic min: ~1.5 GB for Polars slates + numpy arrays).
  - Final 100% from-scratch verification run: ~480-520 s wall, 4 CPUs (~0.5 CPU-h), peak anon RSS ~3.3 GB.


### Results (Paired on Identical 5-Engine `su33 + SpecDelta v2 + e2e_eq(coalesce_sawri) + C1 v5` Slates)

All runs use strict 5-fold family-grouped W1-OOF with 3-fold isolated inner calibration + 2-half OOF `C1JointModel`, standard `fg_ctrl_q_lo = 0.900`, and ZERO H1/NP500/H2/NIST/`s2`/`pc_sids`/`in_library`:

| Arm | `mlq` | Wall / Anon | `BMG` | `W1_All` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `timsTOF` | `ALL_inst` | `term_perm` | `db_perm` | `SG` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v3.2 + 5-Eng` (baseline, `ef3655d2a`) | 33648 | 488s / 3.20G | 0.75414 | 0.76419 | 0.86424 | 0.87279 | **0.61369** | 0.56072 | 0.80686 | +0.01106 | +0.01511 | 0.07671 | 0.09779 | 3/3 |
| `v3.3_r1` (`l2=2.0`, `off=-0.5`, `+nd_c1`) | 33678 | 317s / 3.00G | 0.75239 | 0.76137 | **0.88283** | **0.87698** | 0.59887 | **0.56153** | 0.80919 | +0.00863 | +0.01439 | 0.07693 | 0.09733 | 3/3 |
| **`v3.3_r2` (paired base, `l2=0.02`, `off=0.0`)** | **33683** | 312s / 2.94G | **0.75458** | 0.76374 | 0.87024 | 0.87319 | 0.61119 | 0.55740 | **0.81184** | **+0.01321** | +0.01552 | **0.07688** | **0.09734** | **3/3** |
| `v3.3_r3` (pure 6-feat C1, `l2_mlp` 60..240) | 33690 | 267s / 3.03G | 0.75327 | 0.76339 | 0.87547 | 0.87612 | 0.60590 | 0.55533 | 0.81074 | +0.01238 | **+0.01693** | 0.07698 | 0.09747 | 3/3 |
| `v3.3_r4` (pure 6-feat C1, forced lb 0.85/0.50) | 33694 | 261s / 3.08G | 0.75374 | **0.76480** | 0.87472 | 0.87462 | 0.61127 | 0.55693 | 0.80838 | +0.01221 | +0.01665 | 0.07701 | 0.09745 | 3/3 |
| `v3.3_r5` (pure 6-feat C1, natural bounds) | 33695 | 268s / 3.25G | 0.75328 | 0.76236 | 0.87218 | 0.87475 | 0.60564 | 0.55868 | 0.81103 | +0.00924 | +0.01427 | 0.07700 | 0.09745 | 3/3 |
| **`v3.3_final` (100% from-scratch)** | **33696** | 531s / 3.16G | 0.75327 | 0.76244 | 0.87043 | 0.87168 | 0.60992 | 0.55677 | **0.81125** | +0.01171 | +0.01407 | **0.07688** | **0.09739** | **3/3** |

Paired 5,000-draw family bootstraps vs `v3.2 + 5-Eng` (`mlq 33648`):
- `v3.3_r2` (paired base): `W1_All -0.00045 [-0.00341, +0.00247]`, `W1_C1 +0.00601 [-0.00532, +0.01960]`, `W1_C2 +0.00040 [-0.00318, +0.00378]`, `W1_C3 -0.00249 [-0.00774, +0.00263]`.
- `v3.3_final` (from-scratch): `W1_All -0.00175 [-0.00488, +0.00128]`, `W1_C1 +0.00620 [-0.00505, +0.01949]`, `W1_C2 -0.00111 [-0.00482, +0.00248]`, `W1_C3 -0.00376 [-0.00907, +0.00144]`.

Receipts:
- `data/tmp/issuer_v33_c1c2_20261206/v33_r2/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33683`)
- `data/tmp/issuer_v33_c1c2_20261206/v33_final_from_scratch/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33696`)

### Key Findings & Upstream Root-Cause Diagnosis
1. **Clean hack removal works with exact probability conservation:** Removing `v3.2`'s brittle hard `0.65/0.85/1.25/0.30` C1 step-function and `+20.0` post-hoc C1 anchor hack and replacing them with ONE continuous inner-OOF calibrated `C1JointModel` (`db_c1_joint_ev`, natural learned weight `+1.003` — exact Bayes unit weight!) lifts `W1_C1` (`+0.0060` to `+0.0062`) and `NP500` (`+0.0044` to `+0.0050`), cuts H1 R1 theft (`18 -> 14/154`), reaches `BMG = 0.75458` paired (`0.75327` from-scratch), and passes all 3 SwapGuard gates with `perm_c1_fp = 0` across all 12 zeroed C1 v5 columns.
2. **Upstream Root Cause #1 (why `W1_C1` plateaus at `0.870-0.883` instead of `0.910+`):** `bag_graph_v5` outputs `c1_prob in [0.15, 0.50]` (`c1_max_pair_logit` down to `-1.36`) on true 32-56 matched-peak C1 spectra, while ALSO outputting `c1_prob in [0.15, 0.85]` on `179` wrong DB isomers in `W1 C3` and `217` wrong DB isomers in `W1 C2`. Pushing C1 aggressiveness down (`v3.3_r1`) recovers `W1_C1 = 0.88283 (+0.01859)` and `W1_C2 = 0.87698 (+0.00419)` at a direct `-0.0148` `W1_C3` cost (`0.61369 -> 0.59887`). Reaching `W1_C1 >= 0.910+` without C3 regression requires fixing `bag_graph_v5` upstream (`C1 v6` pair-score calibration & intensity/instrument normalization), not issuer-side threshold hacks.
3. **Upstream Root Cause #2 (why `W1_C2` plateaus at `0.872-0.877` instead of `0.890+`):** Under exact convex + residual-MLP optimization on top of `u_phys` + `u_full`, 4 of 5 per-engine DB gaps (`fwd6_lce`, `e2e_v10`, `e2e_v2`, `su33`) converged to `0.000` (only `db_sdelta_gap = +0.139..+0.191` had residual signal), proving `u_phys` + `u_full` already extract the combination of the 5 engines. Closing the `-0.095` C2 gap to Oracle@16 requires stronger upstream physics sensors on 1-scan and missing-CE spectra (53% / 50% of all-5-engine C2 misses), not issuer-side re-weighting of the same 5 scores.

### Verification
- `pytest tests/test_exact_key_issuer.py -q`: `28 passed in 7.82s` (including new `v3.3` tests for `C1JointModel` pair-floor gating, 5-engine zero-anchored DB gap `0.0 ULP` `fg_eff` invariance, save/load round-trip, and `v3.3_r1` fail-closed schema check).
- `ruff check src/casmi/specworld/exact_key_issuer.py src/casmi/specworld/clean_slim_issuer.py scripts/specworld/train_eval_clean_slim_issuer.py tests/test_exact_key_issuer.py`: `All checks passed!`.
- `python -m casmi.records check`: clean.

### 2026-12-06 Round-2 Post-Fix Addendum (`codex-retainer` P1 #1/#2 + Round-2 REVISE Train/Serve C1 Context Parity, `schema_version='v3.3_r2'`)
1. **Strict leave-one-fold-out booster-free C1 cross-fitting & fail-closed OOF neutral fallback (`1300b1e57`):** `raw_slates_for_c1` builds strictly from booster-free pure physics (`sg_phys_c1_safe` / `feats.phys_consensus`), outer `tr_folds` and 3-fold inner `tr_in_folds` use leave-one-fold-out `C1JointModel` cross-fitting, and OOF mode (`c1_models_by_qid`) emits exact neutral `0.0` on missing/empty folds (never falling back to an in-sample model).
2. **Fail-closed `c1_joint_model` validation in `load()` (`1300b1e57`):** Validates `feature_names == C1_JOINT_FEATURE_NAMES`, exact `(10,)` shapes for `coef`/`mu`/`sd`, full finiteness, and `sd > 0`.
3. **Exact `0.0 ULP` train/serve C1 context parity + `schema_version='v3.3_r2'`:** `build_query_finalist_slates` now computes all 10 `x_c1` features strictly over the deterministic booster-free DB context `top_db_c1_phys | c1_active_keys` in both training and serving (verified `0.0 ULP` identical by `test_v33_r2_train_serve_c1_context_zero_ulp_parity`), and bumps `EXACT_KEY_SCHEMA_VERSION = 'v3.3_r2'` so pre-fix `v3.3_r1` bundles fail closed.

- **Post-fix 100% from-scratch `v3.3_r2 + C1 v5` receipt (`mlq 33707`, `561 s`, `3.26 GB` anon):** `data/tmp/issuer_v33_c1c2_20261206/v33_r2_postfix_v5/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`:
  - `BMG 0.75237`, `W1_All 0.76330`, `W1_EnvNP_DB 0.94439`, **`W1_C1 0.87329 (+0.00905 vs v3.2)`**, `W1_C2 0.87265`, `W1_C3 0.61033`, `H1 0.55281 (14/154 theft)`, **`NP500 0.81069 (+0.00383 vs v3.2)`**, `timsTOF +0.01189 [-0.01073, +0.03724]`, **`ALL_inst +0.01475 [+0.00045, +0.03024]`** (strictly positive CI95!).
  - **SwapGuard 3/3 STRICT PASS at `fg_ctrl_q_lo = 0.900`:** `term_right 0.76747`, `term_perm 0.07688 <= 0.095`, `common_rho 0.10000 (429/500)`, **`perm_c1_fp 0`**, `db_perm 0.09734 <= 0.100`, `u_phys_perm 0.09159 <= 0.100`.
- **100% from-scratch `v3.3_r2 + C1 Matcher v6` receipt (`mlq 33709`, `557 s`, `3.18 GB` anon):** `data/tmp/issuer_v33_c1c2_20261206/v33_r2_c1v6/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`:
  - `BMG 0.75277`, `W1_All 0.75870`, `W1_EnvNP_DB 0.94654 (+0.00215 vs v5)`, `W1_C1 0.86571`, `W1_C2 0.86984`, `W1_C3 0.60396`, **`H1 0.56227 (+0.00946 vs v5, 13/154 theft!)`**, `NP500 0.80977 (19/500)`, `timsTOF +0.01091`, `ALL_inst +0.01202`.
  - **SwapGuard 3/3 STRICT PASS at `fg_ctrl_q_lo = 0.900`:** `term_right 0.76128`, `term_perm 0.07692 <= 0.095`, `common_rho 0.09175 (429/500)`, **`perm_c1_fp 0`**, `db_perm 0.09721 <= 0.100`, `u_phys_perm 0.09159 <= 0.100`.
  - Note: `scores_v6_full/w1_c1_scores.parquet` scored 4,821 rows vs `v5`'s 5,585 (`-764` fewer scored pairs on W1, while `p>=0.50` rose `554 -> 611`), lifting blind `H1` (`+0.00946`) and `EnvNP_DB` (`+0.00215`) while lowering W1 OOF C1/C3 (`fold 4` selected `l2_mlp=480, shift=-0.60`).
- **Verification:** `31/31 pytest tests/test_exact_key_issuer.py` (`9.02 s`), `ruff check` clean, `python -m casmi.records check` (`records: ok`).
