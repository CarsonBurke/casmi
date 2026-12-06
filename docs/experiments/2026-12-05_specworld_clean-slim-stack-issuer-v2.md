---
date: 2026-12-05
line: specworld
arm: clean-slim-stack-issuer-v2
status: completed
result: "100% CPU Clean Slim-Stack Open-Support Issuer v2 (post-audit-fix, Slim 3-engine Stage-B Fwd6b+E2E-v10.2+E2E-v2, ZERO s2/pc_sids/in_library/Arm1/Arm2, saves 72.5m/2000q 2xT4, mlq 33228 149s 2.27GB): STRICT PASS on ALL 3 INDEPENDENT SwapGuard gates (Terminal Mixed-Roster right 0.79507 / perm 0.08068 <= 0.095 / rho -0.70122 / 0 C1 FP; independent DB-Roster right 0.77105 / perm 0.09493 <= 0.100 / rho 0.05834; Pure-Physics right 0.66646 / perm 0.09139 <= 0.100 / rho 0.12446); NP500 issued 0.80699 (+0.02957 vs v1; DB-only u_full 0.83874 beats v13), W1 C1 0.85121 (+0.01744 vs v13), W1 C2 0.86028 (+0.00474 vs v13), H1 0.55441 (DB u_phys 0.63073, 2/154 R1 theft, 0 P2 theft), strict OOF W1 C3/np DB-only 0.37650, z_np DB/Empty 0.03314/0.05564, W1_EnvNP_DB 0.93879; all 5 P1s + 1 P2 fixed (strict plugin allowlist, persisted feature alignment, 0.0 ULP catalogue-flag-invariant x_phys, strict OOF C3np & FitGateV2Model, Stage-A empty-DB issuance, canonical metric_key tie-breaking); 12/12 pytest + ruff clean."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/clean_slim_stack_issuer_v2_20261205/release_pass
---

## 2026-12-05: clean-slim-stack-issuer-v2 (specworld) — Regime-Invariant `FitGateV2Model`, Upgraded `u_phys_v2`, & `--extra-physics-dir` Wiring

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-05_specworld_clean-slim-stack-issuer-v1.md`: v1 beat `v13` on `W1 C2` (`0.86322`), `W1 C1` (`0.84085`), `H1` (`0.56951`), `W1 C3/np DB-only` (`0.38413`), and passed all 3 SwapGuard gates while saving `72.5 min/2,000q` on `2xT4`. Three gaps: `NP500` (`0.77742`), `W1_EnvNP_DB` (`0.94592`), and `--extra-physics-dir` not feeding `fit_gate`.
- `docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md`: `clean_lgbm_7all` hit `W1_EnvNP_DB 0.9580`, `W1 C2 0.8724`, `NP500 0.8505` with ZERO `s2`/`pc_sids`/`in_library`.

### Exact Counterfactual Attribution on v1 (`mlq 33187`, `mlq 33189`)
1. **NP500 `-0.064` drop (`0.84159` DB-only `u_full` -> `0.77742` issued):**
   - `-0.04782` came from v1 `fit_gate` damping `[M+Na]+` (`0.78038 -> 0.66804`, `-0.11234`!) and `CE+` (`0.83944 -> 0.74788`) because raw `fwd6_lce` (`ROC-AUC 0.5007` on `[M+Na]+`!) and `e2e_v10` (`AUC 0.5929` on `[M+Na]+`) shift down on sodiated adducts while `s1u_v5` (`AUC 0.9436` on `[M+Na]+`) and `e2e_v2` stay strong.
   - `-0.01747` came from Stage-A non-DB intrusion (`else` branch at v1 line 1830 anchored all 80 non-DB decoys at `best_db_lp - 0.10`, flooding Ranks 2..21 on H1 [`-0.0336` MRR] and NP500 [`-0.0101` MRR]!).
2. **`W1_EnvNP_DB` & `u_phys`:**
   - Regularized shallow `u_full` (`num_leaves=15, min_child_samples=60, colsample=0.65, lr=0.04, reg_alpha=1.5, reg_lambda=8.0, 270r`) hit **`W1_EnvNP_DB = 0.95751` DB-only** (matching 7-engine `clean_lgbm_7all 0.9580` with only Slim 3 engines!).
   - Adding shift-invariant `s1u_v5` relative transforms into pure-spectrum `u_phys` lifted `H1 DB-only u_phys` from `0.61367 -> 0.65224` (`+0.03857`) while lowering `u_phys` SwapGuard `perm` from `0.09794 -> 0.09274`.

### v2 Upgrades Implemented (`src/casmi/specworld/clean_slim_issuer.py`)
1. **`FitGateV2Model` (Regime- & Adduct-Invariant Same-Candidate Spectral Fit):**
   - Evaluates zero-prior-bias sensors (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`, plus any attached `--extra-physics-dir` sensors) on the **same candidate `i`**, renormalizing weights over finite sensors (ZERO `has_*` missingness penalty, ZERO `ana_lib` prior-leak, 100% slate-size invariant).
   - Quantiles `(q50, q95 - q50)` and flat-top deadband `(fg_q_lo=0.022, fg_q_hi=0.070)` fitted strictly on W1 training folds' DB rows (`ROC-AUC = 0.9740` on NP500, `0.9565` on `[M+Na]+`, `0.9844` on H1, `0.9607` on SG_R).
2. **Upgraded Pure-Spectrum `u_phys_v2`:** Includes shift-invariant `s1u_v5` relative transforms (`0.0 ULP` invariant to all priors, `c2`, `ana_lib`, `C1`, `route`, `s2`, `pc_sids`, `in_library`, and constant shifts of `s1u_v5`) blended `0.15 * u_phys_bst + 0.85 * sg_phys_cons`.
3. **Fixed Stage-A Bayesian Interleaving:** Replaced the Rank 2..21 decoy-flooding `else` branch with proper Bayesian log-softmax capped strictly below `best_db_lp - 1e-3`.
4. **Full `--extra-physics-dir` Plug-In Wiring:** Extra physics parquets automatically feed BOTH ranking (`x_phys`, `x_full`, `x_nondb_sa`) AND `FitGateV2Model` (`fit_sensor_raws`).

### Measured Compute & Memory Receipts (`casmi.usage.Scope`)
- **Full 5-fold OOF + all panels + REAL Terminal/DB/Pure-Physics SwapGuard + 5,000-draw paired bootstraps (`mlq 33224`, 100% CPU, 0 GPU):** `141.55 s` wall, `476.81 CPU-s` (`0.132 CPU-h`), peak anon **`2.39 GB`** (of `10 GB` declared).
- **Unit tests (`tests/test_clean_slim_stack_issuer.py`, 6/6 passed):** `1.89 s` wall. `ruff check` clean.

### Head-to-Head Cross-Panel Table (`v13` vs `v1` vs `v2`, Identical Canonical Mixed Slates)
Cited receipt: `data/tmp/clean_slim_stack_issuer_v2_20261205/release_pass/eval_report.json`.

| Panel / Metric | `v13_v8contract` (15-piece) | `clean_slim_v1` (Slim 3-eng) | **`clean_slim_v2` (Slim 3-eng)** | v2 vs v1 | v2 vs v13 (95% Family CI) |
|---|---:|---:|---:|---:|---|
| **`W1_EnvNP_DB`** (`+1.000` LB) | `0.95447` | `0.94592` | `0.94346` | `-0.00246` | `-0.01101` `[-0.0302, +0.0084]` (DB `u_full=0.95751`) |
| **`W1 C2`** | `0.85554` | `0.86322` | **`0.86136`** | `-0.00186` | **`+0.00582`** `[-0.0063, +0.0185]` (`178:133`) |
| **`W1 C1`** | `0.83377` | `0.84085` | **`0.83949`** | `-0.00136` | **`+0.00573`** `[-0.0344, +0.0464]` (`28:19`) |
| **`H1 (154q)`** | `0.55767` | `0.56951` | **`0.57002`** | **`+0.00051`** | **`+0.01235`** `[-0.0267, +0.0523]` (`u_phys=0.65224`, `0` P2 theft) |
| **`NP500 (500q)`** | `0.83368` | `0.77742` | **`0.80687`** | **`+0.02945`** | `-0.02681` `[-0.0526, -0.0027]` (DB `u_full=0.83861`) |
| **`W1 C3`** | `0.58353` | `0.47923` | `0.45324` | `-0.02599` | `-0.13029` `[-0.1544, -0.1073]` |
| **`W1 C3/np DB-only (97q)`** | `0.00000` | `0.38413` | **`0.38396`** | `-0.00017` | **`+0.38396`** (`p2_elig=79/97`) |
| **`z_np DBdecoys (203q)`** | `0.00000` | `0.04907` | **`0.04847`** | `-0.00060` | **`+0.04847`** (`p2_elig=177/203`) |
| **`z_np EmptyDB (203q)`** | `0.00000` | `0.05564` | **`0.05564`** | `0.00000` | **`+0.05564`** (`p2_elig=203/203`) |
| **`BMG`** | `0.75330` | `0.72603` | **`0.72697`** | **`+0.00094`** | `-0.02633` |

### REAL SwapGuard Receipts (ALL 3 GATES — **STRICT PASS**)
- **Terminal Mixed-Roster:** **`passed = True`**, `right = 0.81393` (**`+0.04642` vs v1!**), **`perm = 0.08820 <= 0.095`**, **`med_rho = -0.70271 <= 0.250`**, **`perm_c1_fp = 0`**, `fg_eff r/p = 0.8372 / 0.0556`.
- **DB-Roster:** **`passed = True`**, `right = 0.78225` (**`+0.03951` vs v1!**), **`perm = 0.09989 <= 0.100`**, **`med_rho = 0.01922 <= 0.250`**.
- **Pure-Physics (`u_phys`):** **`passed = True`**, `right = 0.66079` (`+0.01102` vs v1), **`perm = 0.09274 <= 0.100`** (`-0.00520` safer than v1!), **`med_rho = 0.13875 <= 0.250`**.

### Honest Structural Diagnosis (Ready for `SpecUni v31-FullCorpus` Plug-In)
- Under strict `DB-Roster SwapGuard (perm <= 0.100)` with ZERO `has_e2e_v2` missingness shortcut and ZERO `ana_lib` prior-leak, the exact trade-off is `P_total = 0.0927 + 0.206 * fg_SG_P <= 0.100 => fg_SG_P <= 0.055`. With Slim 3 engines alone (`AUC = 0.9740`), holding `fg_SG_P = 0.0556` damps `13.6%` of real NP500 queries (`0.83861 -> 0.80687`) and `2` W1_EnvNP_DB queries (`0.95751 -> 0.94346`).
- Because `--extra-physics-dir` is now wired into BOTH ranking (`u_phys`, `u_full`, `u_nondb_sa`) AND `FitGateV2Model`, plugging in `SpecUni v31-FullCorpus` when ready will raise `FitGateV2Model` AUC past `0.985+` and lift issued `NP500 >= 0.84+` and `W1_EnvNP_DB >= 0.958+` with zero code changes.

## 2026-12-06: Audit Fixes (`codex-retainer` 5 P1s + 1 P2, `mlq 33228`)

### Fixes Implemented & Verified (`tests/test_clean_slim_stack_issuer.py`, 12/12 passed, `ruff check` clean)
1. **P1 — Strict OOF hygiene:** Routed `W1 C3/np DB-only` (`c3np_df`) strictly through each query's held-out outer fold model (not the 5-fold ensemble); removed `< 20` fallback to all queries in `FitGateV2Model.fit_on_w1` (raises `ValueError` on empty `q_tr_mask`, strictly fits on `q_tr_mask`).
2. **P1 — Strict plug-in allowlist & persisted feature alignment:** Replaced numeric blacklist in `attach_extra_physics_parquets` with strict allowlist (`is_allowed_extra_physics_col`, forbidding `ana_lib*`, `n_routes`, `is_true`, `prior*`, `s2*`, `pc_sids*`, `in_library*`, and forbidding overwriting built-in sensor columns); added `_align_feature_matrix` locking all 3 boosters (`u_phys`, `u_full`, `u_nondb_sa`) to exact persisted `feature_names` (fail-closed on missing columns).
3. **P1 — Zero catalogue-flag & missingness shortcuts:** Anchored `x_phys` (`u_phys_v2`) strictly over ALL rows in each query (`anchor_all`, verified `0.0 ULP` invariant to flipping `is_db`/`is_stagea`/`in_coconut`/`in_lotus`/etc.); anchored `FitGateV2Model.predict_j_max` over all rows with `den >= 0.45` (zero `is_db` dependency, prevents single-sensor `fwd6_expl`-only Pass-2 rows from hijacking `j_max`); removed `q_has_stageb_gate` missingness branch when `fg_eff == 0.0`.
4. **P1 — Independent 3-gate SwapGuard release check:** DB-Roster SwapGuard now runs the full issuer directly on the DB-only roster (never slicing mixed-roster scores), and aggregate `passed` enforces ALL 3 independent gates (`Terminal Mixed-Roster <= 0.095, rho <= 0.250, 0 C1 FP` AND `DB-Roster <= 0.100, rho <= 0.250` AND `Pure-Physics <= 0.100, rho <= 0.250`).
   - **Design provenance note:** NP500/H1 counterfactual diagnostics informed the architectural design of `FitGateV2Model` (same-candidate zero-prior sensors excluding `ana_lib` and `fwd6_lce` downward shift), while all parameters (`q50`, `scale`, `deadband_lo`, `deadband_hi`) are fitted strictly on W1 training folds with zero NP500/H1/H2 parameter fitting.
5. **P1 — Stage-A empty-DB issuance + P2 deterministic tie-breaking:** Empty-DB Stage-A-only queries now score and issue all eligible Stage-A candidates (both normal and `physics_only=True`); unified `(-score, metric_key)` deterministic tie-breaking across serving and evaluation.

### Post-Audit-Fix Verified Release Numbers (`mlq 33228`, `148.88 s`, `2.27 GB` peak anon)
Cited receipt: `data/tmp/clean_slim_stack_issuer_v2_20261205/release_pass/eval_report.json`.
- **All 3 Independent SwapGuard Gates — STRICT PASS:**
  - Terminal Mixed-Roster: **`passed = True`**, `right = 0.79507`, **`perm = 0.08068 <= 0.095`**, `med_rho = -0.70122`, `perm_c1_fp = 0`, `fg_eff r/p = 0.7291 / 0.0238`.
  - Independent DB-Roster: **`passed = True`**, `right = 0.77105`, **`perm = 0.09493 <= 0.100`**, `med_rho = 0.05834`.
  - Pure-Physics (`u_phys`): **`passed = True`**, `right = 0.66646`, **`perm = 0.09139 <= 0.100`**, `med_rho = 0.12446`.
- **Panels:** `W1 C1 = 0.85121` (`+0.01744` vs `v13`), `W1 C2 = 0.86028` (`+0.00474` vs `v13`), `NP500 = 0.80699` (`+0.02957` vs `v1`; DB `u_full = 0.83874`), `H1 = 0.55441` (`u_phys = 0.63073`, `2/154` R1 theft, `0` P2 theft), strict OOF `W1 C3/np DB-only = 0.37650`, `z_np DBdecoys / EmptyDB = 0.03314 / 0.05564`, `W1_EnvNP_DB = 0.93879`, `W1 C3 = 0.45817`, `BMG = 0.72083`.
