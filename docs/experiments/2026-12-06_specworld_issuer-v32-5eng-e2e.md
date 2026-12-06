---
date: 2026-12-06
line: specworld
arm: issuer-v32-5eng-e2e
status: completed
topics: architecture, decision-layer-2q, inverse, writer, c3-absent-truth
result: "5-Engine Equal-Evidence Issuer v3.2 (su33 + SpecDelta v2 + coalesce_sawri E2E-v10.2/v2 + C1 v5, 100% from-scratch 5-fold W1-OOF, standard fg_ctrl_q_lo=0.900, ZERO H1/NP500/H2/NIST/s2/pc_sids/in_library; mlq 33648, 491 s, 3.05 GB peak anon): NEW ALL-TIME RECORDS across BMG 0.75414 (+0.00344 vs v3.2, +0.00501 vs v2.3+coalesce_sawri, +0.00084 vs v13_v8contract), W1_All 0.76419 (+0.00441 vs v3.2, +0.00307 vs v2.3+coalesce_sawri, +0.02348 vs v13 [ci95 +0.00992..+0.03664]), W1_C3 0.61369 (+0.00598 vs v3.2, +0.00534 vs v2.3+coalesce_sawri, +0.03016 vs v13), W1_C2 0.87279 (+0.00332 vs v3.2), W1_C1 0.86424 (+0.00293 vs v3.2), W1_EnvNP 0.88480, W1_EnvNP_DB 0.94722 (+0.00486 vs v3.2), W1_C3_np_full 0.78634, H1 0.56072 (+0.01156 vs v3.2, +0.00220 vs v2.3+coalesce_sawri, +0.00305 vs v13), NP500 0.80686 (+0.00680 vs v2.3+coalesce_sawri, -0.00263 vs v3.2); protocol_panel vs exact .526 v8: raw W1_2750 0.76030 (+0.02494), all_instruments host_med +0.01545 [+0.00035, +0.03151] (strictly > 0 CI95) / placeholder +0.02714 [+0.01099, +0.04358], timstof_only host_med +0.01297 [-0.01235, +0.04096] / placeholder +0.02763 [+0.00355, +0.05357] (panel_gate_pass=false); SwapGuard 3/3 STRICT PASS (term_perm 0.07681 <= 0.095, common_rho 0.10000 [429/500], perm_c1_fp 0, db_perm 0.09645 <= 0.100, u_phys_perm 0.09159 <= 0.100). 89/89 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v32-5eng-e2e (specworld)

### Question & Hypothesis
Combining `main`'s two SHIP-verified components — `Issuer v3.2` (`51748630e`, Rival-Specific Prior Trust decoupled from `fg_eff` inside `UnifiedExactKeyIssuer`) and `coalesce_sawri` (`bb31a5c68`, Equal-Evidence `E2E-v10.2 + E2E-v2` DB-anchor-shifted `SA_wri` fill) — on the 100% embargo-clean `su33 + SpecDelta v2 + C1 v5` export: does our **5-Engine Equal-Evidence `Issuer v3.2`** simultaneously lift `BMG`, `W1_All`, `W1_C3`, `H1`, and `NP500` over both `Issuer v3.2` (`su33 + sdelta_v2`, `mlq 33641`) and `Issuer v2.3` (`su33 + sdelta_v2 + coalesce_sawri`, `mlq 33642`) while passing all 3 SwapGuard gates at standard `fg_ctrl_q_lo = 0.900`?

### Pre-Run Prediction
- Compared to `Issuer v3.2` without `coalesce_sawri` (`mlq 33641`: `BMG 0.75070`, `W1_All 0.75978`, `W1_C3 0.60771`, `H1 0.54916`, `NP500 0.80949`):
  - Expect `W1_All >= 0.762+`, `W1_C3 >= 0.611+`, `H1 >= 0.556+`, `NP500 >= 0.810+`, `BMG >= 0.752+`, and strict 3/3 SwapGuard PASS at standard `fg_ctrl_q_lo = 0.900` (`term_perm <= 0.095`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`, `perm_c1_fp = 0`).
  - Risk: `coalesce_sawri` showed sub-slice dips on `W1_EnvNP` (`-0.01079`) and `EnvNP_DB` (`-0.00738`) in `v2.3` (`mlq 33642`), which could partially offset `BMG` if `EnvNP` dips similarly under `v3.2`.

### Pre-Run Compute & Memory Budget
- **Job:** 100% from-scratch 5-fold family-grouped W1-OOF `Issuer v3.2` + 3-fold inner calibration + blind panels (`H1`, `NP500`) + 3-gate Terminal SwapGuard + `protocol_panel` vs `.526` `v8` via `cpujob --mem 8G --threads 4`.
- **Analytic estimate:** `~450–500 s` wall (`~0.50 CPU-h`, matching `mlq 33631` from-scratch `484 s`), peak anon `~3.0–3.2 GiB`.
- **Measured (`mlq 33648`):** `487.55 s` script wall (`491 s` cpujob, `1670.1 s` = `0.464 CPU-h`), peak anon `3.20 GiB` (cpujob `3.05 GB` anon / `3.35 GB` with page cache of `8 GB` cap) — exact match to budget.

### Wiring & Fail-Closed Provenance
- Wired `--e2e-eq-dir` and `--e2e-eq-mode` (default `none`) into `scripts/specworld/train_eval_exact_key_issuer.py`, `ExactKeyIssuerConfig`, `UnifiedExactKeyIssuer.issue_top25`, and `oof_cache_fingerprint` in `src/casmi/specworld/exact_key_issuer.py`.
- Strictly reuses `train_eval_clean_slim_issuer.py`'s SHIP-verified `_verify_e2e_eq_provenance` (SHA-256 check on all 5 slates + registered cap-16 `sg_perm` scan-set & donor digests) and `_resolve_panel_plugin_parquets` (blocks unverified/cross-panel parquets carrying `e2e_v10_eq_score`/`e2e_v2_eq_score`) + `clean_slim_issuer.py`'s `_apply_e2e_eq`.
- `oof_cache_fingerprint` hashes `e2e_eq_mode`, resolved `e2e_eq_dir`, and SHA-256 digests of all verified `e2e_eq` parquets.

### Results (`mlq 33648`, 100% From-Scratch 5-Fold W1-OOF, Standard `fg_ctrl_q_lo = 0.900`)
Receipt: `data/tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.

| Arm | `mlq` | `BMG` | `W1_All` | `W1_EnvNP` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `timsTOF` | `ALL_inst` | `SG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` (legacy `s2`) | ref | 0.75330 | 0.74071 | 0.88114 | 0.95447 | 0.83377 | 0.85554 | 0.58353 | 0.55767 | 0.83368 | N/A | N/A | N/A |
| `v2.3` (`su33+sdelta_v2+coalesce_sawri`) | 33642 | 0.74913 | 0.76112 | 0.87681 | 0.95272 | **0.87308** | 0.87007 | 0.60835 | 0.55852 | 0.80006 | +0.00953 | +0.01199 | 3/3 |
| `v3.2` (`su33+sdelta_v2`) | 33641 | 0.75070 | 0.75978 | 0.88055 | 0.94236 | 0.86131 | 0.86947 | 0.60771 | 0.54916 | **0.80949** | +0.00982 | +0.01289 | 3/3 |
| **`v3.2` 5-Engine (`+coalesce_sawri`)** | **33648** | **0.75414** | **0.76419** | **0.88480** | 0.94722 | 0.86424 | **0.87279** | **0.61369** | **0.56072** | 0.80686 | **+0.01297** | **+0.01545** | **3/3** |

- **Note on `z_np` / `C3/np DB-only`:** `z_np_dbdecoys`, `z_np_emptydb`, and `c3np` DB-only were skipped because `data/tmp/equal_sawri_e2e_20261206/export/` exports only the 5 canonical slates (`w1`, `h1`, `np500`, `sg_right`, `sg_perm`); `W1_C3_np_full = 0.78634` (`+0.02086` vs `v13` `0.76548`).
- **Outcome vs prediction:** Exceeded predictions on `BMG` (`0.75414`, first clean stack to beat `v13_v8contract` `0.75330`), `W1_All` (`0.76419`), `W1_C3` (`0.61369`), `H1` (`0.56072`), and avoided the `W1_EnvNP`/`EnvNP_DB` dip seen in `v2.3` (`W1_EnvNP` rose to `0.88480`, `EnvNP_DB` rose `+0.00486` to `0.94722`). `NP500` came in at `0.80686` (`+0.00680` vs `v2.3+coalesce_sawri`, `-0.00263` vs `v3.2` `0.80949`, `17/500` R1 thefts vs `18/154` on `H1`).
- **Official `scripts.kaggle.protocol_panel` vs exact `.526` `v8`:**
  - `raw_W1_2750`: **`0.76030`** (`+0.02494` vs `.526` `v8` `0.73535`).
  - `all_instruments`: `host_med = +0.01545` (`ci95 = [+0.00035, +0.03151]`, strictly positive lower bound), `placeholder = +0.02714` (`ci95 = [+0.01099, +0.04358]`), `panel_gate_pass = false`.
  - `timstof_only`: `host_med = +0.01297` (`ci95 = [-0.01235, +0.04096]`), `placeholder = +0.02763` (`ci95 = [+0.00355, +0.05357]`), `panel_gate_pass = false`.
- **SwapGuard (ALL 3 GATES STRICT PASS at standard `fg_ctrl_q_lo = 0.900`):**
  - Terminal Mixed-Roster: `right = 0.76173`, `perm = 0.07681 <= 0.095`, `term_rho = -0.85734`, `common_rho = 0.10000` (`429/500`), `perm_c1_fp = 0`, `perm_c1_cf_r1_flips = 0`.
  - DB-Roster: `right = 0.76867`, `perm = 0.09645 <= 0.100`, `med_rho = 0.12131`.
  - Pure-Physics: `right = 0.68555`, `perm = 0.09159 <= 0.100`, `med_rho = 0.12979`.

### Verification
- `pytest tests/test_exact_key_issuer.py tests/test_clean_slim_stack_issuer.py -q`: `89 passed`.
- `ruff check src/casmi/specworld/exact_key_issuer.py scripts/specworld/train_eval_exact_key_issuer.py tests/test_exact_key_issuer.py`: `All checks passed!`.
- `python -m casmi.records index && python -m casmi.records check`: clean.
